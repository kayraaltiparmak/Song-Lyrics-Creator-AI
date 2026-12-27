import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import site
site.addsitedir(str(Path(__file__).resolve().parent / ".web_packages"))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import generation_service

ROOT = Path(__file__).resolve().parent
executor = ThreadPoolExecutor(max_workers=1)
model_status = {"state": "loading", "message": "Model yükleniyor…"}
generation_busy = False
logger = logging.getLogger("arabesk")


async def load_in_background():
    try:
        await asyncio.get_running_loop().run_in_executor(executor, generation_service.load_model)
        model_status.update(state="ready", message="Model hazır")
    except Exception:
        logger.exception("Yerel model yüklenemedi")
        model_status.update(state="error", message="Model yüklenemedi. Sunucu terminalindeki hatayı kontrol edin.")


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(load_in_background())
    yield
    await task
    executor.shutdown(wait=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def local_requests(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin not in ("http://127.0.0.1:8000", "http://localhost:8000"):
        return JSONResponse({"detail": "Bu istek kaynağına izin verilmiyor."}, status_code=403)
    return await call_next(request)


async def body_text(request, key, maximum):
    try:
        data = await request.json()
    except ValueError:
        raise HTTPException(400, "Geçersiz istek.")
    text = data.get(key) if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "Lütfen boş olmayan bir metin girin.")
    text = text.strip()
    if len(text) > maximum:
        raise HTTPException(400, f"Metin en fazla {maximum} karakter olabilir.")
    return text


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/status")
def status():
    return dict(model_status)


@app.post("/api/generate")
async def generate(request: Request):
    global generation_busy
    prefix = await body_text(request, "prefix", 120)
    if len(prefix.splitlines()) != 1:
        raise HTTPException(400, "Başlangıç tek satır olmalı.")
    if model_status["state"] != "ready":
        raise HTTPException(503, model_status["message"])
    if generation_busy:
        raise HTTPException(409, "Bir üretim devam ediyor. Tamamlanınca yeniden deneyin.")
    generation_busy = True
    try:
        return await asyncio.get_running_loop().run_in_executor(executor, generation_service.generate, prefix)
    except ValueError as error:
        raise HTTPException(422, str(error))
    except Exception:
        logger.exception("Söz üretiminde hata")
        raise HTTPException(500, "Model üretimi tamamlayamadı. Sunucu terminalindeki hatayı kontrol edin.")
    finally:
        generation_busy = False


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, workers=1, reload=False)


