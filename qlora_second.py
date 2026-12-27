import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from qlora_first import (LoRA, MODEL, ROOT, SETTINGS, batches, evaluate, longest_match,
                         memory, render, reset, restore, save_checkpoint, update, words, write_json)
from qlora_repeat_analysis import PROMPTS, SEEDS, repetitions

SOURCE = ROOT / "reports/qlora_first"
VARIANTS = ("base", "first_best", "new_25", "new_50", "new_75", "new_100")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def prepare(directory):
    directory.mkdir(exist_ok=False)
    train = read_rows(SOURCE / "train.jsonl")
    dev_bytes = (SOURCE / "dev.jsonl").read_bytes()
    dev = read_rows(SOURCE / "dev.jsonl")
    clean = []
    for row in train:
        stats = repetitions(row["target"])
        if not any(stats[key] for key in ("exact", "normalized", "similar")):
            clean.append(row)
    assert (len(train), len(clean), len(dev)) == (3270, 2235, 343)
    assert not ({r["song_id"] for r in clean} & {r["song_id"] for r in dev})
    with (directory / "train.jsonl").open("x", encoding="utf8") as stream:
        for row in clean:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "dev.jsonl").write_bytes(dev_bytes)
    report = dict(before=len(train), removed=len(train)-len(clean), after=len(clean), dev=len(dev),
                  dev_sha256=hashlib.sha256(dev_bytes).hexdigest(), sample_seed=42,
                  samples=[{key: r[key] for key in ("song_id", "prompt", "target")}
                           for r in random.Random(42).sample(clean, 10)])
    write_json(directory / "data_report.json", report)
    print("Data", report["before"], report["removed"], report["after"], flush=True)


def load(config):
    import bitsandbytes as bnb

    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    quantized = [layer for layer in model.modules() if isinstance(layer, bnb.nn.Linear4bit)]
    assert len(quantized) == config["nf4_layers"]
    assert all(layer.weight.quant_state is not None and layer.weight.quant_type == "nf4"
               for layer in quantized)
    model.requires_grad_(False)
    model.config.use_cache = False
    adapters, wrappers = {}, []
    for name, module in list(model.named_modules()):
        target = name.split(".")[-1]
        if target in config["targets"] and ".self_attn." in name:
            assert isinstance(module, bnb.nn.Linear4bit)
            parent, attribute = name.rsplit(".", 1)
            wrapper = LoRA(module, config["r"], config["alpha"], config["dropout"])
            setattr(model.get_submodule(parent), attribute, wrapper)
            wrappers.append(wrapper)
            adapters[name + ".a"] = wrapper.a
            adapters[name + ".b"] = wrapper.b
    assert len(wrappers) == model.config.num_hidden_layers * len(config["targets"])
    return model, wrappers, adapters


def train_epoch(model, adapters, train, dev, config, directory):
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == config["trainable_parameters"]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    order = train.copy()
    random.Random(config["seed"]+1).shuffle(order)
    groups = list(batches(order, config["gradient_accumulation"]))
    milestones = {math.ceil(len(groups)*pc/100): pc for pc in (25, 50, 75, 100)}
    start = monotonic()
    baseline = evaluate(model, dev)
    assert math.isfinite(baseline)
    history = [dict(step=0, dev_loss=baseline, seconds=monotonic()-start, **memory())]
    write_json(directory / "loss.json", history)
    print("Initial", history[0], flush=True)
    seen, running_sum, running_tokens = 0, 0., 0
    model.train()
    with (directory / "train_steps.csv").open("x", encoding="utf8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["step", "seen", "response_tokens", "loss", "gradient_norm", "seconds"])
        for step, batch in enumerate(groups, 1):
            tokens = sum(len(r["ids"])-r["response_start"] for r in batch)
            loss, norm = update(model, batch, optimizer, params)
            seen += len(batch)
            running_sum += loss*tokens
            running_tokens += tokens
            out.writerow([step, seen, tokens, loss, norm, monotonic()-start])
            stream.flush()
            if step % 20 == 0:
                print("Train", step, seen, loss, memory(), flush=True)
            if step in milestones:
                pc = milestones[step]
                save_checkpoint(directory / f"checkpoint_{pc}.pt", adapters, optimizer, config, step, 1, seen)
                dev_loss = evaluate(model, dev)
                assert math.isfinite(dev_loss)
                history.append(dict(step=step, percent=pc, seen=seen, dev_loss=dev_loss,
                                    interval_train_loss=running_sum/running_tokens,
                                    seconds=monotonic()-start, **memory()))
                write_json(directory / "loss.json", history)
                print("Milestone", history[-1], flush=True)
                running_sum, running_tokens = 0., 0
                model.train()
    assert seen == len(train)
    model.gradient_checkpointing_disable()


def compare(model, wrappers, adapters, directory):
    original = read_rows(SOURCE / "train.jsonl")
    retained = read_rows(directory / "train.jsonl")
    indices, targets, source_lines = {}, {}, {}
    for label, dataset in (("original", original), ("filtered", retained)):
        index = defaultdict(list)
        for row in dataset:
            tokens = words(row["target"])
            for offset in range(len(tokens)-7):
                index[tuple(tokens[offset:offset+8])].append((tokens, offset, row["song_id"]))
        indices[label] = index
        targets[label] = {tuple(words(r["target"])) for r in dataset}
        source_lines[label] = {line.strip() for r in dataset for line in r["target"].splitlines()}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model.eval().requires_grad_(False)
    count = 0
    with (directory / "ham_ciktilar.jsonl").open("x", encoding="utf8") as stream:
        for label in VARIANTS:
            for wrapper in wrappers:
                wrapper.enabled = label != "base"
            if label != "base":
                path = SOURCE / "best.pt" if label == "first_best" else directory / f"checkpoint_{label[4:]}.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                assert set(adapters) == set(checkpoint["adapters"])
                restore(adapters, checkpoint["adapters"])
            for prompt, seed in product(PROMPTS, SEEDS):
                torch.manual_seed(seed)
                inputs = tokenizer(render(tokenizer, prompt), add_special_tokens=False,
                                   return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    tokens = model.generate(**inputs, **SETTINGS)[0, inputs.input_ids.shape[1]:].tolist()
                raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                start = raw.lstrip()
                matches = {}
                for key, index in indices.items():
                    length, song = longest_match(raw, index)
                    matches[key] = dict(words_8_plus=length, song_id=song,
                        full=tuple(words(raw)) in targets[key],
                        exact_lines=len({ln.strip() for ln in raw.splitlines()} & source_lines[key]))
                record = dict(variant=label, prompt=prompt, seed=seed, output=raw, token_ids=tokens,
                              **repetitions(raw), matches=matches,
                              starts=start.startswith(prompt) and (
                                  len(start)==len(prompt) or not start[len(prompt)].isalnum()),
                              reached_160=len(tokens)==160 and tokens[-1] not in model.generation_config.eos_token_id)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                count += 1
                print("Generation", label, PROMPTS.index(prompt)+1, seed, len(tokens), flush=True)
    assert count == 120


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "compare"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    if args.stage == "prepare":
        prepare(directory)
        return
    first = json.loads((SOURCE / "config.json").read_text(encoding="utf8"))
    config = first | dict(max_epochs=1, train_examples=2235, gradient_checkpointing=True,
                          training_use_cache=False, experiment="filtered")
    del config["training_budget_seconds"]
    if args.stage == "train":
        write_json(directory / "config.json", dict(first=first, second=config,
                                                  prompts=PROMPTS, seeds=SEEDS))
    model, wrappers, adapters = load(config)
    if args.stage == "train":
        torch.manual_seed(config['seed'])
        reset(adapters)
        train_epoch(model, adapters, read_rows(directory / "train.jsonl"),
                    read_rows(directory / "dev.jsonl"), config, directory)
    else:
        compare(model, wrappers, adapters, directory)


if __name__ == "__main__":
    main()

