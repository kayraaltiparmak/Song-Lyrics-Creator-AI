import json
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from itertools import combinations, product
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from qlora_first import LoRA, MODEL, ROOT, SETTINGS, longest_match, render, restore, words, write_json

PROMPTS = ("Bu gece", "Yalnız kaldım", "Bir gün dönersen", "İçimde bir yara",
           "Yollarına baktım", "Gözlerim doldu", "Sensiz geçen yıllar", "Kaderime küstüm",
           "Dön artık", "Son mektubun")
SEEDS = (42, 123)
VARIANTS = {
    "A": SETTINGS,
    "B": SETTINGS | dict(temperature=.8, top_p=.9, repetition_penalty=1.1),
    "C": SETTINGS | dict(temperature=.9, top_p=.95, repetition_penalty=1.15),
    "D": SETTINGS | dict(temperature=.9, top_p=.95, repetition_penalty=1.15, no_repeat_ngram_size=4),
}


def repetitions(text):
    lines = [line for line in text.splitlines() if line.strip()]
    keys = [tuple(words(line)) for line in lines]
    exact, normalized, similar = [], [], []
    for i, j in combinations(range(len(lines)), 2):
        if lines[i].strip() == lines[j].strip():
            exact.append([i+1, j+1])
        elif keys[i] and keys[i] == keys[j]:
            normalized.append([i+1, j+1])
        else:
            left, right = (" ".join(keys[k]) for k in (i, j))
            if (min(len(keys[i]), len(keys[j])) >= 2 and
                    SequenceMatcher(None, left, right, autojunk=False).ratio() >= .85):
                similar.append([i+1, j+1])
    return dict(lines=len(lines), exact=exact, normalized=normalized, similar=similar)


def main():
    source = ROOT / "reports/qlora_first"
    directory = ROOT / "reports" / datetime.now().strftime("repeat_analysis_%Y%m%d_%H%M%S_%f")
    directory.mkdir()
    train = [json.loads(line) for line in (source / "train.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(train) == 3270
    index, audit = defaultdict(list), []
    targets = set()
    for row in train:
        target = row["target"]
        targets.add(tuple(words(target)))
        tokens = words(target)
        for offset in range(len(tokens) - 7):
            index[tuple(tokens[offset:offset+8])].append((tokens, offset, row["song_id"]))
        repeat = repetitions(target)
        if any(repeat[k] for k in ("exact", "normalized", "similar")):
            audit.append(dict(song_id=row["song_id"], **repeat))
    counts = {label: sum(bool(row[label]) for row in audit)
              for label in ("exact", "normalized", "similar")}
    counts["normalized_or_exact"] = sum(bool(row["exact"] or row["normalized"]) for row in audit)
    counts["similar_without_exact"] = sum(bool(row["similar"] and not (row["exact"] or row["normalized"])) for row in audit)
    counts["any"] = len(audit)
    write_json(directory / "data_audit.json", dict(total=len(train), counts=counts, matches=audit))
    print(directory, counts, flush=True)
    write_json(directory / "settings.json", dict(prompts=PROMPTS, seeds=SEEDS, variants=VARIANTS,
                                                 checkpoint=str(source / "best.pt")))
    checkpoint = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert checkpoint["step"] == 400 and Path(config["model"]) == MODEL
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    adapters = {}
    for key in checkpoint["adapters"]:
        name, side = key.rsplit(".", 1)
        if side != "a":
            continue
        parent, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent)
        wrapper = LoRA(getattr(parent, attr), config["r"], config["alpha"], config["dropout"])
        setattr(parent, attr, wrapper)
        adapters[name + ".a"] = wrapper.a
        adapters[name + ".b"] = wrapper.b
    assert set(adapters) == set(checkpoint["adapters"])
    restore(adapters, checkpoint["adapters"])
    model.eval().requires_grad_(False)
    eos = model.generation_config.eos_token_id
    records = []
    with (directory / "ham_ciktilar.jsonl").open("x", encoding="utf8") as stream:
        for variant, prompt, seed in product(VARIANTS, PROMPTS, SEEDS):
            inputs = tokenizer(render(tokenizer, prompt), add_special_tokens=False, return_tensors="pt").to("cuda")
            torch.manual_seed(seed)
            with torch.inference_mode():
                ids = model.generate(**inputs, **VARIANTS[variant])[0, inputs.input_ids.shape[1]:].tolist()
            raw = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            match, song = longest_match(raw, index)
            record = dict(variant=variant, prompt=prompt, seed=seed, output=raw,
                          generated_token_ids=ids, **repetitions(raw),
                          starts=raw.lstrip().startswith(prompt) and (
                              len(raw.lstrip()) == len(prompt) or not raw.lstrip()[len(prompt)].isalnum()),
                          full_training_match=tuple(words(raw)) in targets,
                          training_match_words_at_least_8=match, match_song_id=song,
                          reached_160=len(ids) == 160 and ids[-1] not in eos)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)
            print(variant, PROMPTS.index(prompt)+1, seed, len(ids), flush=True)
    assert len(records) == len(VARIANTS)*len(PROMPTS)*len(SEEDS)


if __name__ == "__main__":
    main()
