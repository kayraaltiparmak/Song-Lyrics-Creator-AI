"""Terminal ve web için aynı yerel model, adaptör ve aday seçimi."""
import secrets
import threading
from time import perf_counter

CHECKPOINT = "epoch1_75"
PRESET = "A"
_state = None
_lock = threading.Lock()


def load_model():
    global _state
    with _lock:
        if _state is None:
            from stanza_generation import load_generator, training_index, use_checkpoint
            model, tokenizer, adapters = load_generator()
            use_checkpoint(adapters, CHECKPOINT)
            _state = (model, tokenizer, training_index())
    return _state


def select(prefix):
    """GPU çağrılarını sırayla çalıştırır."""
    load_model()
    with _lock:
        from stanza_generation import select_stanza
        model, tokenizer, index = _state
        result = select_stanza(model, tokenizer, prefix, PRESET, secrets.randbits(32),
                               index, early_stop=True)
        return result


def generate(prefix):
    started = perf_counter()
    result = select(prefix)
    if not result["passed"]:
        raise ValueError("Uygun dört dize bulunamadı. Yeniden deneyebilir veya başlangıcı değiştirebilirsiniz.")
    return dict(text=result["candidates"][result["selected_index"]]["output"],
                    seconds=round(perf_counter()-started, 2))

