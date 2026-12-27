import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CONFIG = json.loads((ROOT / "project_config.json").read_text(encoding="utf8"))
MODEL_DIR = ROOT / CONFIG["model_dir"]
INSTRUCTION = ("Verilen başlangıç dizesini koruyarak Türkçe arabesk tarzında "
               "6–8 dizelik şarkı sözü yaz. Yalnızca şarkı sözlerini döndür.")
PROMPTS = ("Bu gece", "Yalnız kaldım", "Bir gün dönersen")
SEEDS = (42, 123, 2026)
SETTINGS = dict(do_sample=True, temperature=.8, top_p=.9, top_k=0,
                max_new_tokens=256, repetition_penalty=1., num_beams=1, use_cache=True)


def messages_for(prompt):
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": prompt}]


def memory(torch):
    free, total = torch.cuda.mem_get_info()
    return {key: round(value / 2**20, 2) for key, value in {
        "allocated_mib": torch.cuda.memory_allocated(),
        "reserved_mib": torch.cuda.memory_reserved(),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(),
        "peak_reserved_mib": torch.cuda.max_memory_reserved(),
        "gpu_free_mib": free, "gpu_total_mib": total,
    }.items()}


def load(precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Bu çalışma için CUDA gerekir.")
    index_path = MODEL_DIR / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Sabit model revision dosyaları eksik: {MODEL_DIR}")
    index = json.loads(index_path.read_text(encoding="utf8"))
    required = {"config.json", "tokenizer_config.json", "tokenizer.json",
                "generation_config.json", *index["weight_map"].values()}
    missing = sorted(name for name in required if not (MODEL_DIR / name).is_file())
    if missing:
        raise FileNotFoundError(f"Model dosyaları eksik: {', '.join(missing)}")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = dict(dtype=dtype, device_map={"": 0}, local_files_only=True,
                  use_safetensors=True, trust_remote_code=False, attn_implementation="sdpa")
    if precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, **kwargs).eval()
    torch.cuda.synchronize()
    devices = sorted({str(param.device) for param in model.parameters()})
    if devices != ["cuda:0"]:
        raise RuntimeError(f"Beklenmeyen model yerleşimi: {devices}")
    if precision == "nf4":
        import bitsandbytes as bnb
        layers = [layer for layer in model.modules() if isinstance(layer, bnb.nn.Linear4bit)]
        if not layers or any(layer.weight.quant_state is None or layer.weight.quant_type != "nf4"
                             for layer in layers):
            raise RuntimeError("NF4 katmanları doğrulanamadı.")
    else:
        layers = []
    metadata = dict(model=MODEL_ID, revision=REVISION, precision=precision, dtype=str(dtype),
                    devices=devices, gpu=torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda, python=sys.version.split()[0],
                    nf4_layers=len(layers), load_seconds=round(perf_counter() - started, 3),
                    load_memory=memory(torch), fine_tuning=False,
                    attention=model.config._attn_implementation,
                    quantization_config=kwargs["quantization_config"].to_dict() if layers else None)
    return torch, model, tokenizer, metadata


def generate(torch, model, tokenizer, prompt, seed):
    from transformers import set_seed

    messages = messages_for(prompt)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    config = model.generation_config
    effective = config.to_dict() | SETTINGS
    set_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.inference_mode():
        sequence = model.generate(**inputs, **SETTINGS)
    torch.cuda.synchronize()
    seconds = round(perf_counter() - started, 3)
    gpu_memory = memory(torch)
    ids = sequence[0, inputs.input_ids.shape[1]:].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = effective.get("eos_token_id")
    eos_ids = eos if isinstance(eos, list) else [eos]
    truncated = len(ids) >= SETTINGS["max_new_tokens"] and ids[-1] not in eos_ids
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    counts = Counter(line.casefold() for line in lines)
    return dict(prompt=prompt, seed=seed, messages=messages, rendered_prompt=rendered,
                generated_token_ids=ids, output=text, new_tokens=len(ids), seconds=seconds,
                gpu_memory=gpu_memory, token_limit=truncated, nonempty_lines=len(lines),
                follows_line_count=6 <= len(lines) <= 8,
                starts_with_prompt=bool(lines and lines[0].startswith(prompt)),
                repeated_lines=sum(count - 1 for count in counts.values()),
                generation_config=effective)


def benchmark(torch, model, tokenizer, metadata):
    directory = ROOT / "reports" / datetime.now(timezone.utc).strftime("baseline_%Y%m%dT%H%M%S_%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    packages = {}
    for package in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub",
                    "tokenizers", "safetensors"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    info = metadata | dict(packages=packages, enable_thinking=False, samples=rows)
    for prompt, seed in product(PROMPTS, SEEDS):
        row = generate(torch, model, tokenizer, prompt, seed)
        rows.append(row)
        (directory / "baseline_samples.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")
        with (directory / "baseline_samples.txt").open("a", encoding="utf8", newline="\n") as file:
            file.write(f"=== {prompt} | tohum {seed} | token sınırı: {row['token_limit']} ===\n")
            file.write(row["output"] + "\n\n")
        print(f"{prompt} / {seed}: {row['new_tokens']} token, {row['seconds']} sn", file=sys.stderr)
    print(directory)


def main():
    parser = argparse.ArgumentParser(description="Qwen ile yerel Türkçe arabesk söz üretimi.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt")
    mode.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("nf4", "native"), default="nf4")
    args = parser.parse_args()
    torch, model, tokenizer, metadata = load(args.precision)
    if args.benchmark:
        benchmark(torch, model, tokenizer, metadata)
    elif args.prompt is not None:
        print(generate(torch, model, tokenizer, args.prompt, args.seed)["output"])
    else:
        while True:
            try:
                prompt = input("Başlangıç dizesi (çıkış: /çık): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.casefold() in {"/çık", "/exit"}:
                break
            if prompt:
                print(generate(torch, model, tokenizer, prompt, args.seed)["output"])


if __name__ == "__main__":
    main()
