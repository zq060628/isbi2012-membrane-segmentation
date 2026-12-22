"""Serve the ModelArts and experimental ISBI segmentation models."""

from argparse import Namespace
import base64
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial
from io import BytesIO
import json
import logging
from pathlib import Path
import re
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import mindspore as ms
import numpy as np
from PIL import Image, UnidentifiedImageError
import xgboost as xgb

from compare_isbi import load_model
from runs.isbi2012.boundary_ranking.decoder_reversal import decoder
from runs.isbi2012.boundary_ranking.edge_budget import cases_from_arrays
from runs.isbi2012.boundary_ranking.edge_gate import predict_masks, predictor
from runs.isbi2012.boundary_ranking.structure import infer
from train import predict_slice


ROOT = Path(__file__).resolve().parent
ISBI_RUNS = ROOT / "runs" / "isbi2012"
DATASET_ROOT = ROOT / "data" / "demo-datasets"
PERFORMANCE_ROOT = ISBI_RUNS / "demo" / "dataset-performance"
CHECKPOINT = ISBI_RUNS / "modelarts" / "bce_dice" / "best.ckpt"
DEFAULT_MODEL = "modelarts"
MAX_UPLOAD = 2 * 1024 * 1024
IMAGE_SIZE = (512, 512)
LOGGER = logging.getLogger("uvicorn.error")


def load_experimental():
    ranking = ISBI_RUNS / "boundary_ranking"
    reference, model, _ = decoder(ISBI_RUNS / "matched_control", ranking / "structure")
    ranker, profile = predictor(xgb, Namespace(out=ranking / "edge_gate"))
    if profile is None or not profile["eligible"]:
        raise ValueError("Experiment has no eligible boundary ranking profile")

    def predict(image: np.ndarray) -> np.ndarray:
        images = (image,)
        [((base, gap, distance), delta, _, _)], _ = infer(model, images, reference)
        if not base.any() or base.all():
            return base
        # Match the field precision used when fitting and evaluating the ranker.
        fields = {"base": (base,), "gap": (gap.astype(np.float32),),
                  "distance": (distance.astype(np.float32),), "delta": (delta.astype(np.float32),)}
        return predict_masks(xgb, ranker, profile, images, cases_from_arrays(fields))[0]

    return predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = {
        DEFAULT_MODEL: partial(predict_slice, load_model(CHECKPOINT)),
        "experimental": load_experimental(),
    }
    app.state.inference_lock = Lock()
    LOGGER.info("ModelArts and experimental checkpoints loaded on MindSpore %s CPU", ms.__version__)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise HTTPException(status_code=415, detail="请上传 PNG 或 JPEG 图像。")
            if image.size != IMAGE_SIZE or getattr(image, "n_frames", 1) != 1:
                raise HTTPException(status_code=422, detail="请上传单张 512 × 512 图像。")
            return image.convert("L")
    except Image.DecompressionBombError as error:
        raise HTTPException(status_code=422, detail="请上传单张 512 × 512 图像。") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(status_code=415, detail="无法读取图像，请检查 PNG 或 JPEG 文件。") from error


def make_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    original = image.convert("RGB")
    foreground = Image.new("RGB", image.size, (58, 223, 203))
    tinted = Image.blend(original, foreground, 0.48)
    return Image.composite(tinted, original, mask)


def encode_png(image: Image.Image) -> str:
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def segment_image(model: str, predict: Callable[[np.ndarray], np.ndarray], lock: Lock, data: bytes) -> dict:
    image = decode_image(data)
    normalized = np.asarray(image, dtype=np.float32)[None] / 255.0
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="推理引擎正在处理另一张图像，请稍后重试。")
    try:
        start = perf_counter()
        prediction = predict(normalized)
        elapsed_ms = (perf_counter() - start) * 1000
    finally:
        lock.release()
    mask = Image.fromarray(prediction.astype(np.uint8) * 255)
    return {
        "model": model,
        "mask_png": encode_png(mask),
        "overlay_png": encode_png(make_overlay(image, mask)),
        "inference_ms": round(elapsed_ms, 1),
        "membrane_fraction": float(prediction.mean()),
    }


@app.get("/api/health")
def health(request: Request):
    return {"status": "ready", "engine": "MindSpore", "device": "CPU", "models": list(request.app.state.models)}


@app.get("/api/datasets")
def dataset_catalog():
    catalog = DATASET_ROOT / "catalog.json"
    if not catalog.is_file():
        return {"datasets": []}
    contents = json.loads(catalog.read_text(encoding="utf-8"))
    for dataset in contents["datasets"]:
        evaluated = PERFORMANCE_ROOT / f"{dataset['id']}.json"
        if evaluated.is_file():
            dataset["performance"] = json.loads(evaluated.read_text(encoding="utf-8"))["profiles"]
    return contents


@app.get("/api/dataset-images/{dataset}/{volume}/{filename}")
def dataset_image(dataset: str, volume: str, filename: str):
    if (not all(re.fullmatch(r"[a-z0-9-]+", value) for value in (dataset, volume))
            or not re.fullmatch(r"[0-9]{3}(?:-mask)?\.png", filename)):
        raise HTTPException(status_code=404, detail="找不到所选切片。")
    path = DATASET_ROOT / dataset / volume / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="找不到所选切片。")
    return FileResponse(path, media_type="image/png")


@app.post("/api/segment")
async def segment(request: Request, model: str = DEFAULT_MODEL):
    predict = request.app.state.models.get(model)
    if predict is None:
        raise HTTPException(status_code=400, detail="请选择可用的推理模型。")
    upload = bytearray()
    async for chunk in request.stream():
        if len(upload) + len(chunk) > MAX_UPLOAD:
            raise HTTPException(status_code=413, detail="文件超过 2 MiB，请压缩后重试。")
        upload.extend(chunk)
    return await run_in_threadpool(
        segment_image, model, predict, request.app.state.inference_lock, bytes(upload)
    )


app.mount("/", StaticFiles(directory=ROOT / "dist", html=True, check_dir=False), name="demo")
