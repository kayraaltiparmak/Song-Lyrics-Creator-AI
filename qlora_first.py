import argparse
import json
import math
import random
import re
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from itertools import product
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "arabesk_ai/qwen4b_quality/models/Qwen3-4B-Instruct-2507-cdbee75f17c01a7cc42f958dc650907174af0554"
INSTRUCTION = ("Verilen başlangıçla başlayan dört dizelik Türkçe arabesk söz yaz. "
               "Yalnızca dört dizeyi döndür.")
SETTINGS = dict(do_sample=True, temperature=.7, top_p=.8, top_k=20,
                max_new_tokens=160, repetition_penalty=1., no_repeat_ngram_size=0,
                num_beams=1, use_cache=True)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
LABEL = re.compile(r"\[[^\]]+\]|\(?(?:nakarat|kıta|giriş|köprü|çıkış|ara geçiş|chorus|verse|intro|bridge|outro|refrain|repeat)(?:\s*\d+)?\s*[:)]?", re.I)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def words(text):
    return re.findall(r"[^\W_]+", text.lower().replace("i\u0307", "i"))


def signature(song):
    tokens = words(song["lyrics"])
    text = " ".join(tokens)
    return text, set(zip(tokens, tokens[1:], tokens[2:])), {
        text[i:i + 5] for i in range(len(text) - 4)
    }


def similar(left, right):
    if left[0] == right[0]:
        return True
    for a, b, minimum, jaccard, containment in (
        (left[1], right[1], 8, .65, .80), (left[2], right[2], 80, .76, .88)
    ):
        smaller = min(len(a), len(b))
        if smaller >= minimum:
            shared = len(a & b)
            if shared / (len(a) + len(b) - shared) >= jaccard:
                return True
            if shared >= 2 * minimum and shared / smaller >= containment:
                return True
    return False


def render(tokenizer, prompt, target=None):
    messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": prompt}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=target is None)


def prepare(tokenizer, directory):
    config = json.loads((ROOT / "project_config.json").read_text(encoding="utf8"))
    songs = {split: [json.loads(line) for line in (ROOT / config[f"{split}_data"])
                     .read_text(encoding="utf8").splitlines()] for split in ("train", "dev")}
    dev_keys = [(song, signature(song)) for song in songs["dev"]]
    reports, result = {}, {}
    for split in ("dev", "train"):
        rows, lengths, excluded_songs = [], [], []
        seen = set()
        stats = Counter()
        for song in songs[split]:
            if split == "train":
                key = signature(song)
                match = next((other["id"] for other, ref in dev_keys
                              if song["id"] == other["id"] or similar(key, ref)), None)
                if match is not None:
                    excluded_songs.append([song["id"], match])
                    stats["cross_split_song"] += 1
                    continue
            for block in re.split(r"\n\s*\n", song["lyrics"]):
                blocks = [[]]
                for source in block.splitlines():
                    line = source.strip()
                    if LABEL.fullmatch(line):
                        stats["section_labels"] += 1
                        blocks.append([])
                    elif words(line):
                        blocks[-1].append(line)
                for lines in filter(None, blocks):
                    for start in range(0, len(lines), 4):
                        verse = lines[start:start + 4]
                        if len(verse) < 4:
                            stats["single_line" if len(verse) == 1 else "two_or_three_lines"] += 1
                            continue
                        if len({tuple(words(line)) for line in verse}) == 1:
                            stats["four_identical_lines"] += 1
                            continue
                        first_words = list(re.finditer(r"\S+", verse[0]))
                        if len(first_words) < 2:
                            stats["short_prefix"] += 1
                            continue
                        width = min(len(first_words), 2 + len(rows) % 3)
                        prompt = verse[0][:first_words[width - 1].end()]
                        target = "\n".join(verse)
                        key = tuple(words(target))
                        if key in seen or (split == "train" and key in dev_verses):
                            stats["duplicate_verse"] += 1
                            continue
                        prefix = render(tokenizer, prompt)
                        full = render(tokenizer, prompt, target)
                        assert full.startswith(prefix + target)
                        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                        ids = tokenizer.encode(full, add_special_tokens=False)
                        assert ids[:len(prefix_ids)] == prefix_ids
                        end = ids.index(tokenizer.eos_token_id, len(prefix_ids))
                        ids = ids[:end + 1]
                        lengths.append(len(ids))
                        if len(ids) > 512:
                            stats["over_512"] += 1
                            continue
                        seen.add(key)
                        rows.append(dict(song_id=song["id"], prompt=prompt, target=target,
                                         ids=ids, response_start=len(prefix_ids)))
        if split == "dev":
            dev_verses = seen
        assert rows
        ordered = sorted(lengths)
        reports[split] = dict(source_songs=len(songs[split]), examples=len(rows),
                              represented_songs=len({row["song_id"] for row in rows}),
                              excluded=dict(stats), excluded_song_pairs=excluded_songs,
                              token_percentiles={p: ordered[int((len(ordered)-1)*p/100)]
                                                 for p in (0, 50, 95, 99, 100)},
                              sample=[{k: row[k] for k in ("song_id", "prompt", "target")}
                                      for row in random.Random(42).sample(rows, 3)])
        result[split] = rows
    reports["max_length"] = max(len(row["ids"]) for rows in result.values() for row in rows)
    write_json(directory / "data_report.json", reports)
    for split, rows in result.items():
        with (directory / f"{split}.jsonl").open("w", encoding="utf8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("Data", {split: len(rows) for split, rows in result.items()}, "max", reports["max_length"], flush=True)


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        self.enabled = True
        self.a = nn.Linear(base.in_features, rank, bias=False, device="cuda")
        self.b = nn.Linear(rank, base.out_features, bias=False, device="cuda")
        nn.init.zeros_(self.b.weight)

    def forward(self, hidden):
        base = self.base(hidden)
        if self.enabled:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                delta = self.b(self.a(self.dropout(hidden)))
            return base + delta.to(base.dtype) * self.scale
        return base


def response_loss(model, row):
    ids = torch.tensor([row["ids"]], device="cuda")
    start = row["response_start"]
    positions = torch.arange(start - 1, ids.shape[1] - 1, device="cuda")
    logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0]
    return F.cross_entropy(logits.float(), ids[0, start:], reduction="sum"), positions.numel()


@torch.no_grad()
def evaluate(model, dev):
    model.eval()
    total, count = torch.zeros((), device="cuda"), 0
    for row in dev:
        loss, tokens = response_loss(model, row)
        total += loss
        count += tokens
    return total.item() / count


def snapshot(adapters):
    return {name: layer.weight.detach().cpu().clone()
            for name, layer in adapters.items()}


def restore(adapters, weights):
    with torch.no_grad():
        for name, layer in adapters.items():
            layer.weight.copy_(weights[name])


def reset(adapters):
    for name, layer in adapters.items():
        if name.endswith(".a"):
            layer.reset_parameters()
        else:
            nn.init.zeros_(layer.weight)


def memory():
    return dict(allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))


def save_checkpoint(path, adapters, opt, config, step, epoch, seen):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(adapters=snapshot(adapters), optimizer=opt.state_dict(),
                    config=config, step=step, epoch=epoch, examples_seen=seen,
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), temporary)
    temporary.replace(path)


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def update(model, batch, opt, params):
    total_tokens = sum(len(row["ids"]) - row["response_start"] for row in batch)
    total_loss = torch.zeros((), device="cuda")
    for row in batch:
        loss, _ = response_loss(model, row)
        (loss / total_tokens).backward()
        total_loss += loss.detach()
    norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
    average = total_loss.item() / total_tokens
    if not math.isfinite(average):
        raise RuntimeError("Non-finite response loss")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return average, norm


def longest_match(output, index):
    tokens = words(output)
    longest, source = 0, None
    for start in range(len(tokens) - 7):
        for candidate, offset, song_id in index.get(tuple(tokens[start:start+8]), ()):
            length = 8
            while (start + length < len(tokens) and offset + length < len(candidate)
                   and tokens[start + length] == candidate[offset + length]):
                length += 1
            if length > longest:
                longest, source = length, song_id
    return longest, source


def compare(model, tokenizer, wrappers, train, directory):
    from collections import defaultdict

    index = defaultdict(list)
    for row in train:
        tokens = words(row["target"])
        for offset in range(len(tokens) - 7):
            index[tuple(tokens[offset:offset+8])].append((tokens, offset, row["song_id"]))
    model.eval()
    results = []
    for variant in ("base", "best"):
        for wrapper in wrappers:
            wrapper.enabled = variant == "best"
        for prompt, seed in product(("Bu gece", "Yalnız kaldım", "Bir gün dönersen"), (42, 123)):
            torch.manual_seed(seed)
            ids = tokenizer(render(tokenizer, prompt), add_special_tokens=False,
                            return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output = model.generate(**ids, **SETTINGS)[0, ids.input_ids.shape[1]:].tolist()
            raw = tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            match, song_id = longest_match(raw, index)
            row = dict(variant=variant, prompt=prompt, seed=seed, output=raw,
                       generated_token_ids=output, nonempty_lines=len(lines),
                       starts_with_prompt=bool(lines and lines[0].startswith(prompt)),
                       exact_four_lines=len(lines) == 4,
                       repeated_lines=len(lines)-len({tuple(words(line)) for line in lines}),
                       longest_training_match_words=match, matching_song_id=song_id,
                       reached_160=len(output) == 160 and output[-1] != tokenizer.eos_token_id)
            results.append(row)
            write_json(directory / "comparison.json", results)
            print("Generation", variant, prompt, seed, len(output), flush=True)
    return results


def run(tokenizer, directory, args):
    train, dev = ([json.loads(line) for line in (directory / f"{split}.jsonl").read_text(
        encoding="utf8").splitlines()] for split in ("train", "dev"))
    clock = monotonic()
    deadline = clock + 45 * 60
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    import bitsandbytes as bnb

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    quantized = [layer for layer in model.modules() if isinstance(layer, bnb.nn.Linear4bit)]
    assert quantized and all(layer.weight.quant_state is not None
                             and layer.weight.quant_type == "nf4" for layer in quantized)
    model.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapters, wrappers = {}, []
    config = dict(model=str(MODEL), r=args.rank, alpha=2*args.rank, dropout=.05,
                  learning_rate=1e-4, weight_decay=0., batch_size=1, gradient_accumulation=8,
                  max_epochs=2, seed=42, targets=PROJECTIONS, training_budget_seconds=2700,
                  max_length=max(len(row["ids"]) for row in train + dev),
                  dev_examples=len(dev), nf4_layers=len(quantized), generation=SETTINGS,
                  adapter_format="local LoRA state dict", dtype="bfloat16")
    for name, module in list(model.named_modules()):
        if name.split(".")[-1] in PROJECTIONS and ".self_attn." in name:
            assert isinstance(module, bnb.nn.Linear4bit)
            parent, attribute = name.rsplit(".", 1)
            wrapper = LoRA(module, config["r"], config["alpha"], config["dropout"])
            setattr(model.get_submodule(parent), attribute, wrapper)
            wrappers.append(wrapper)
            adapters[name + ".a"] = wrapper.a
            adapters[name + ".b"] = wrapper.b
    assert len(wrappers) == model.config.num_hidden_layers * len(PROJECTIONS)
    params = [param for param in model.parameters() if param.requires_grad]
    config["trainable_parameters"] = sum(param.numel() for param in params)
    config["train_examples"] = len(train)
    write_json(directory / "config.json", config)
    print("Adapter parameters", config["trainable_parameters"], flush=True)
    initial = snapshot(adapters)
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
    pilot = []
    shuffled = train.copy()
    random.Random(123).shuffle(shuffled)
    model.train()
    for batch in batches(shuffled[:80], 8):
        pilot.append(update(model, batch, optimizer, params))
        print("Pilot", len(pilot), pilot[-1], flush=True)
    changed = sum(not torch.equal(weights, initial[name]) for name, weights in snapshot(adapters).items())
    assert len(pilot) == 10 and changed > 0 and all(norm > 0 for _, norm in pilot)
    write_json(directory / "pilot.json", dict(steps=pilot, changed_tensors=changed,
        seconds=monotonic()-clock, peak_gpu=memory()))
    del optimizer, initial
    torch.manual_seed(42)
    reset(adapters)
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    rest_start = monotonic()
    baseline = evaluate(model, dev)
    evaluation_seconds = monotonic() - rest_start
    assert math.isfinite(baseline)
    history = [{"step": 0, "dev_loss": baseline}]
    write_json(directory / "loss.json", history)
    print("Initial dev loss", baseline, "evaluation seconds", evaluation_seconds, flush=True)
    best = math.inf
    step, seen = 0, 0
    processed = set()
    status = "completed_two_epochs"
    last_update_seconds = 0.
    for epoch in range(1, 3):
        order = list(range(len(train)))
        random.Random(42 + epoch).shuffle(order)
        model.train()
        for indices in batches(order, 8):
            if monotonic() + max(evaluation_seconds * 1.15, 15) + last_update_seconds + 10 >= deadline:
                status = "stopped_for_time_budget"
                break
            tick = monotonic()
            loss, norm = update(model, [train[i] for i in indices], optimizer, params)
            last_update_seconds = monotonic() - tick
            processed.update(indices)
            step += 1
            seen += len(indices)
            if step % 10 == 0 or step == 1:
                print("Train", epoch, step, seen, loss, norm, flush=True)
            if step % 40 == 0:
                tick = monotonic()
                dev_loss = evaluate(model, dev)
                evaluation_seconds = max(evaluation_seconds, monotonic() - tick)
                history.append(dict(step=step, train_loss=loss, dev_loss=dev_loss))
                write_json(directory / "loss.json", history)
                if dev_loss < best:
                    best = dev_loss
                    save_checkpoint(directory / "best.pt", adapters, optimizer, config, step, epoch, seen)
                save_checkpoint(directory / "last.pt", adapters, optimizer, config, step, epoch, seen)
                print("Development", step, dev_loss, flush=True)
                model.train()
        if history[-1]["step"] != step:
            dev_loss = evaluate(model, dev)
            history.append(dict(step=step, train_loss=loss, dev_loss=dev_loss))
            write_json(directory / "loss.json", history)
            if dev_loss < best:
                best = dev_loss
                save_checkpoint(directory / "best.pt", adapters, optimizer, config, step, epoch, seen)
        if status == "stopped_for_time_budget":
            break
    save_checkpoint(directory / "last.pt", adapters, optimizer, config, step, epoch, seen)
    summary = dict(status=status, steps=step, examples_seen=seen, unique_examples_seen=len(processed),
                   attempt_seconds=monotonic()-clock, main_seconds=monotonic()-rest_start,
                   peak_gpu=memory(), best_dev_loss=best, baseline_dev_loss=baseline,
                   last_dev_loss=history[-1]["dev_loss"])
    write_json(directory / "summary.json", summary)
    print(summary, flush=True)
    if step:
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        restore(adapters, checkpoint["adapters"])
        model.gradient_checkpointing_disable()
        compare(model, tokenizer, wrappers, train, directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if args.stage == "prepare":
        args.directory.mkdir(parents=True, exist_ok=False)
        prepare(tokenizer, args.directory)
    else:
        run(tokenizer, args.directory, args)


if __name__ == "__main__":
    main()
