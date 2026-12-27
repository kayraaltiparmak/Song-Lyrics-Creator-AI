import json
import re
from collections import Counter, defaultdict
from time import perf_counter

import torch
from transformers import AutoTokenizer

from qlora_first import MODEL, ROOT, SETTINGS, longest_match, render, restore, words
from qlora_repeat_analysis import repetitions
from qlora_second import load, read_rows

CHECKPOINTS = {
    "epoch1_75": ROOT / "reports/qlora_second_filtered/checkpoint_75.pt",
    "epoch2_75": ROOT / "reports/qlora_second_epoch2/checkpoint_75.pt",
}
PRESETS = {
    "A": dict(temperature=.65, top_p=.90, repetition_penalty=1.03),
    "B": dict(temperature=.70, top_p=.90, repetition_penalty=1.05),
    "C": dict(temperature=.75, top_p=.92, repetition_penalty=1.08),
    "D": dict(temperature=.80, top_p=.95, repetition_penalty=1.10),
}
PROMPTS = ("Bu gece", "Yalnız kaldım", "Bir gün dönersen", "İçimde bir yara",
           "Yollarına baktım", "Sensiz geçen", "Gözlerimde yaş", "Kaderim",
           "Seni unutamadım", "Seven insan")
META = re.compile(r"^(?:#{1,6}\s|\*\*|[-*]\s|\d+[.)]\s|\[|"
                  r"(?:başlık|açıklama|kıta|nakarat|şarkı sözleri)\s*:|"
                  r"(?:işte|elbette|tabii ki)\b)", re.I)


def training_index():
    """Sekiz ardışık sözcükten başlayan eğitim eşleşmelerinin dizinini kurar."""
    index = defaultdict(list)
    for row in read_rows(ROOT / "reports/qlora_first/train.jsonl"):
        tokens = words(row["target"])
        for start in range(len(tokens) - 7):
            index[tuple(tokens[start:start+8])].append((tokens, start, row["song_id"]))
    return index


def score(text, prefix, index, token_limit=False):
    """Her geçen kurala bir puan verir. Uygun aday bütün kuralları geçer."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tokens = words(text)
    repeat = repetitions(text)
    first = lines[0] if lines else ""
    starts = first.startswith(prefix) and (len(first) == len(prefix)
        or not (prefix[-1].isalnum() and first[len(prefix)].isalnum()))
    peak_word = max(Counter(tokens).values(), default=0)
    token_loop = any(tokens[i:i+n] == tokens[i+n:i+2*n] == tokens[i+2*n:i+3*n]
                     for n in range(1, 5) for i in range(len(tokens)-3*n+1))
    match, song = longest_match(text, index)
    # Ayrı, noktalamasız kısa bir etiket satırı da olası başlık olarak işaretlenir.
    short_label = any(len(words(line)) <= 4 and line.endswith(":") for line in lines)
    rules = dict(four_lines=len(lines)==4, prefix=starts,
                 unique_lines=not (repeat["exact"] or repeat["normalized"]),
                 dissimilar_lines=not repeat["similar"],
                 word_variety=peak_word < 5 or peak_word/len(tokens) <= .25,
                 no_loop=not token_loop and not token_limit,
                 no_heading=not short_label and not any(META.search(line) for line in lines),
                 no_training_quote=match == 0)
    return dict(rules=rules, score=sum(rules.values()), passed=all(rules.values()),
                lines=len(lines), training_match=match, song_id=song,
                token_limit=token_limit, dominant_word_count=peak_word, repeated_phrase=token_loop)


def generate_one(model, tokenizer, prefix, preset, seed, index):
    """Tek ham üretimi, tokenları ve GPU senkronize süreyi kaydeder."""
    inputs = tokenizer(render(tokenizer, prefix), add_special_tokens=False,
                       return_tensors="pt").to("cuda")
    settings = {k: v for k, v in SETTINGS.items() if k != "no_repeat_ngram_size"}
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **(settings | PRESETS[preset]))
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    ids = output[0, inputs.input_ids.shape[1]:].tolist()
    raw = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    return dict(output=raw, ids=ids, seed=seed, seconds=seconds,
                **score(raw, prefix, index, len(ids)==settings["max_new_tokens"] and ids[-1] not in eos))


def select_stanza(model, tokenizer, prefix, preset, seed, index, *, early_stop=False):
    """Önce beş, gerekirse beş aday daha üretir ve en yüksek puanlı adayı seçer."""
    prefix = prefix.strip()
    if not prefix or len(prefix.splitlines()) != 1:
        raise ValueError("Başlangıç tek satır ve dolu olmalı.")
    candidates = []
    for offset in (0, 5):
        for index_in_round in range(5):
            candidates.append(generate_one(model, tokenizer, prefix, preset,
                                           seed+offset+index_in_round, index))
            # İlk tam puanlı aday eşitlik kuralına göre sonraki adayları zaten geçer.
            if early_stop and candidates[-1]["passed"]:
                return dict(selected_index=len(candidates)-1, passed=True, candidates=candidates)
        if any(row["passed"] for row in candidates):
            break
    best = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
    return dict(selected_index=best, passed=candidates[best]["passed"], candidates=candidates)


def load_generator():
    """Yerel NF4 tabanı bir kez yükler, checkpoint değişiminde yalnız adaptör değişir."""
    checkpoint = torch.load(CHECKPOINTS["epoch1_75"], map_location="cpu", weights_only=True)
    model, _, adapters = load(checkpoint["config"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model.eval().requires_grad_(False)
    return model, tokenizer, adapters


def use_checkpoint(adapters, name):
    checkpoint = torch.load(CHECKPOINTS[name], map_location="cpu", weights_only=True)
    if set(checkpoint["adapters"]) != set(adapters):
        raise ValueError("Adaptör katmanları uyuşmuyor.")
    restore(adapters, checkpoint["adapters"])

