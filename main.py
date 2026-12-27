"""Yerel arabesk üreticisinin Türkçe terminal arayüzü."""

import logging
import os
import secrets
import sys
from time import perf_counter

CHECKPOINT = "epoch1_75"
PRESET = "A"
LINE = "-" * 40
TITLE_LINE = "=" * 40


def configure_terminal():
    """Dosya yönlendirmesi ve Windows terminali için UTF-8 kullan."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)


def run(show_metrics=False):
    """Modeli bir kez hazırla, çıkışa kadar aynı modelle üret."""
    started = perf_counter()
    print(f"{TITLE_LINE}\n      ARABESK ŞARKI SÖZÜ ÜRETİCİSİ\n{TITLE_LINE}\n")
    print("Model yükleniyor...", flush=True)
    import torch
    from transformers.utils import logging as transformer_logging

    from generation_service import load_model, select

    transformer_logging.disable_progress_bar()
    load_model()
    elapsed = perf_counter() - started
    print("Model başarıyla yüklendi.")
    if show_metrics:
        print(f"Açılış: {elapsed:.2f} sn")

    print("\nŞarkı sözünüzün başlangıcını giriniz:")
    while True:
        prefix = input("> ").strip()
        if prefix.casefold() == "q":
            return
        if not prefix:
            print("Lütfen boş olmayan bir başlangıç giriniz.")
            continue

        print("\nŞarkı sözleri oluşturuluyor...", flush=True)
        if show_metrics:
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        result = select(prefix)
        elapsed = perf_counter() - started
        if result["passed"]:
            output = result["candidates"][result["selected_index"]]["output"]
            print(f"\n{LINE}\n{output.strip()}\n{LINE}")
        else:
            print("\nBu başlangıç için uygun dört dize bulunamadı. Yeniden deneyebilir veya farklı bir başlangıç yazabilirsiniz.")

        if show_metrics:
            peak = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            print(f"Üretim: {elapsed:.2f} sn | Aday: {len(result['candidates'])} | "
                  f"GPU tepe tahsis: {peak:.1f} MiB | Tepe rezerv: {reserved:.1f} MiB")
            for candidate in result["candidates"]:
                print(f"Ölçüm: tohum={candidate['seed']} süre={candidate['seconds']:.2f} sn "
                      f"puan={candidate['score']}/8")
        print("\nYeni bir başlangıç giriniz veya çıkmak\niçin 'q' tuşuna basınız.")


def main():
    """Hataları hata akışında göster ve uygun çıkış kodu döndür."""
    configure_terminal()
    if sys.argv[1:] not in ([], ["--olcum"]):
        print("Kullanım: python main.py [--olcum]", file=sys.stderr)
        return 2
    try:
        run(show_metrics="--olcum" in sys.argv)
    except (KeyboardInterrupt, EOFError):
        print("\nUygulama kapatıldı.")
    except Exception as error:
        print(f"Uygulama hatası ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

