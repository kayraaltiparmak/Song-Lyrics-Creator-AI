from baseline_generate import MODEL_DIR, MODEL_ID, REVISION


FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
    "model.safetensors.index.json",
)


def main():
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        if not (MODEL_DIR / filename).is_file():
            hf_hub_download(MODEL_ID, filename, revision=REVISION, local_dir=MODEL_DIR, token=False)
        print(f"Hazır: {filename}", flush=True)


if __name__ == "__main__":
    main()
