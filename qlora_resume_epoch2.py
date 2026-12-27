from collections import defaultdict
from itertools import product
from transformers import AutoTokenizer
from qlora_first import MODEL, SETTINGS, longest_match, render, words
from qlora_repeat_analysis import PROMPTS, SEEDS, repetitions
from qlora_second import read_rows

import csv
import json
import math
import random
from pathlib import Path
from time import monotonic

import torch

import qlora_second as second
from qlora_first import ROOT, batches, evaluate, memory, restore, save_checkpoint, update, write_json

SOURCE = ROOT / "reports/qlora_second_filtered"
DEST = ROOT / "reports/qlora_second_epoch2"
PERCENTAGES = (25, 50, 75, 100)
VARIANTS = tuple(f"new_{pct}" for pct in PERCENTAGES)


def train(config, state, recovering=False):
    model, _, adapters = second.load(config)
    restore(adapters, state["adapters"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    scheduler = None
    if config["learning_rate_policy"] == "cosine_restart_from_half":
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"]
            group["initial_lr"] = config["learning_rate"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=280)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_rows = second.read_rows(DEST / "train.jsonl")
    dev = second.read_rows(SOURCE / "dev.jsonl")
    assert len(train_rows) == 2235 and len(dev) == 343
    random.Random(config["seed"]+2).shuffle(train_rows)
    groups = list(batches(train_rows, config["gradient_accumulation"]))
    assert len(groups) == 280
    milestones = {len(groups)*pct//100: pct for pct in PERCENTAGES}
    start = monotonic()
    if recovering:
        history = json.loads((DEST / "loss.json").read_text(encoding="utf8"))
        offset = state["step"] - 280
        seen = state["examples_seen"] - 2235
        assert history[-1]["global_step"] == state["step"]
        elapsed = history[-1]["seconds"]
        log_name = "train_steps_resumed.csv"
    else:
        baseline = evaluate(model, dev)
        previous_loss = json.loads((SOURCE / "loss.json").read_text(encoding="utf8"))[-1]["dev_loss"]
        assert math.isclose(baseline, previous_loss, rel_tol=1e-6)
        history = [dict(global_step=280, percent=0, seen=0, dev_loss=baseline,
                        lr=optimizer.param_groups[0]["lr"], seconds=monotonic()-start, **memory())]
        write_json(DEST / "loss.json", history)
        offset, seen, elapsed = 0, 0, 0.
        log_name = "train_steps.csv"
    print("Resumed", history[-1], flush=True)
    interval_loss, interval_tokens = 0., 0
    model.train()
    with (DEST / log_name).open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["global_step","epoch_examples","response_tokens","loss","gradient_norm","lr","seconds"])
        for local_step, batch in enumerate(groups[offset:], offset+1):
            step = 280 + local_step
            lr = optimizer.param_groups[0]["lr"]
            loss, norm = update(model, batch, optimizer, params)
            if scheduler:
                scheduler.step()
            tokens = sum(len(row["ids"])-row["response_start"] for row in batch)
            seen += len(batch)
            interval_loss += loss*tokens
            interval_tokens += tokens
            writer.writerow([step,seen,tokens,loss,norm,lr,elapsed+monotonic()-start])
            stream.flush()
            if local_step % 20 == 0:
                print("Train", step, seen, loss, memory(), flush=True)
            if local_step in milestones:
                pct = milestones[local_step]
                saved_config = config | dict(scheduler_state=scheduler.state_dict() if scheduler else None)
                save_checkpoint(DEST / f"checkpoint_{pct}.pt", adapters, optimizer, saved_config,
                                step, 2, 2235+seen)
                dev_loss = evaluate(model, dev)
                assert math.isfinite(dev_loss)
                history.append(dict(global_step=step, percent=pct, seen=seen, dev_loss=dev_loss,
                                    interval_train_loss=interval_loss/interval_tokens,
                                    lr=optimizer.param_groups[0]["lr"], seconds=elapsed+monotonic()-start, **memory()))
                write_json(DEST / "loss.json", history)
                print("Milestone", history[-1], flush=True)
                interval_loss, interval_tokens = 0., 0
                model.train()
    assert seen == 2235


def generate_comparison(model, wrappers, adapters, directory):
    original = read_rows(second.SOURCE / "train.jsonl")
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
    assert count == len(VARIANTS) * len(PROMPTS) * len(SEEDS)


def compare(config):
    model, wrappers, adapters = second.load(config)
    # The shared comparison streams one row per prompt/seed for each selected checkpoint.
    generate_comparison(model, wrappers, adapters, DEST)


def main():
    import sys

    if sys.argv[1] == "compare":
        compare(json.loads((DEST / "config.json").read_text(encoding="utf8")))
        return
    if sys.argv[1] == "recover":
        state = torch.load(DEST / "checkpoint_50.pt", map_location="cpu", weights_only=True)
        assert (state["epoch"], state["step"], state["examples_seen"]) == (2, 420, 3355)
        assert len(state["optimizer"]["state"]) == 288
        assert not any((DEST / f"checkpoint_{pct}.pt").exists() for pct in (75, 100))
        train(state["config"], state, recovering=True)
        return
    state = torch.load(SOURCE / "checkpoint_100.pt", map_location="cpu", weights_only=True)
    assert (state["epoch"], state["step"], state["examples_seen"]) == (1, 280, 2235)
    assert len(state["optimizer"]["state"]) == 288
    rates = {group["lr"] for group in state["optimizer"]["param_groups"]}
    assert len(rates) == 1
    lr = rates.pop()
    scheduler_state = state.get("scheduler") or state["config"].get("scheduler_state")
    assert scheduler_state is None, "Unexpected scheduler state in epoch 1"
    cfg = state["config"] | dict(max_epochs=2, run_epochs=1, source_step=280,
                                 source_lr=lr, source_scheduler=None,
                                 learning_rate_policy="constant_resumed" if lr > 0 else "cosine_restart_from_half",
                                 learning_rate=lr if lr > 0 else 5e-5)
    DEST.mkdir(exist_ok=False)
    write_json(DEST / "config.json", cfg)
    (DEST / "train.jsonl").write_bytes((SOURCE / "train.jsonl").read_bytes())
    print("LR policy", cfg["learning_rate_policy"], cfg["learning_rate"], flush=True)
    train(cfg, state)


if __name__ == "__main__":
    main()


