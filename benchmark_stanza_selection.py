import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from stanza_generation import (CHECKPOINTS, PRESETS, PROMPTS, generate_one, load_generator,
                               select_stanza, training_index, use_checkpoint)

directory = Path("reports/stanza_selection")
directory.mkdir(exist_ok=False)
model, tokenizer, adapters = load_generator()
index = training_index()
screen = {}
with (directory / "screen_raw.jsonl").open("x", encoding="utf8") as stream:
    for ckpt in CHECKPOINTS:
        use_checkpoint(adapters, ckpt)
        for preset in PRESETS:
            rows = []
            for prompt, seed in zip((PROMPTS[0], PROMPTS[1], PROMPTS[3]), (42, 43, 44)):
                row = generate_one(model, tokenizer, prompt, preset, seed, index)
                rows.append(row)
                stream.write(json.dumps(dict(checkpoint=ckpt,preset=preset,prompt=prompt,**row),ensure_ascii=False)+"\n")
                stream.flush()
                print("Screen",ckpt,preset,seed,row["score"],flush=True)
            screen[(ckpt,preset)] = (sum(r["passed"] for r in rows),sum(r["score"] for r in rows))
winner = max(screen, key=screen.get)
print("Winner",winner,screen,flush=True)
with (directory / "screen.json").open("x", encoding="utf8") as f:
    json.dump(dict(winner=winner,scores=[dict(checkpoint=k[0],preset=k[1],passed=v[0],score=v[1])
                                       for k,v in screen.items()]),f,indent=2)
use_checkpoint(adapters, winner[0])
results = []
with (directory / "final_raw.jsonl").open("x", encoding="utf8") as stream:
    for number, prompt in enumerate(PROMPTS, 1):
        start = perf_counter()
        result = select_stanza(model, tokenizer, prompt, winner[1], 1000+100*number, index)
        record = dict(prompt=prompt,seconds=perf_counter()-start,**result)
        stream.write(json.dumps(record,ensure_ascii=False)+"\n")
        stream.flush()
        results.append(record)
        print("Final",number,len(result["candidates"]),result["passed"],flush=True)
all_rows = [r for group in results for r in group["candidates"]]
with (directory / "summary.json").open("x",encoding="utf8") as f:
    json.dump(dict(first_success=sum(g["candidates"][0]["passed"] for g in results),
                   all_candidate_success=sum(r["passed"] for r in all_rows),total_candidates=len(all_rows),
                   chosen_success=sum(g["passed"] for g in results),
                   avg_candidate_seconds=mean(r["seconds"] for r in all_rows),
                   avg_selection_seconds=mean(g["seconds"] for g in results),
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),f,indent=2)
