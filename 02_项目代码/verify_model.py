"""Run one CPU inference and compare it with the saved Ascend prediction."""

import asyncio
from base64 import b64decode
import json
from io import BytesIO

import mindspore as ms
import numpy as np
from PIL import Image

from demo_server import DEFAULT_MODEL, ROOT, app, lifespan, segment_image


async def verify() -> None:
    sample = ROOT / "public" / "preview" / "slice01.png"
    reference = sample.with_name("slice01-mask.png")
    async with lifespan(app):
        result = segment_image(
            DEFAULT_MODEL,
            app.state.models[DEFAULT_MODEL],
            app.state.inference_lock,
            sample.read_bytes(),
        )
    with Image.open(BytesIO(b64decode(result["mask_png"]))) as prediction:
        actual = np.asarray(prediction) == 255
    with Image.open(reference) as prediction:
        expected = np.asarray(prediction) == 255

    dice = 2 * np.count_nonzero(actual & expected) / (actual.sum() + expected.sum())
    assert actual.shape == (512, 512) and dice >= 0.999, f"Unexpected CPU prediction: Dice={dice}"

    evidence = {
        "mindspore": ms.__version__,
        "device": "CPU",
        "model": result["model"],
        "slice": sample.name,
        "shape": list(actual.shape),
        "dice_against_saved_ascend_mask": float(dice),
        "different_pixels": int(np.count_nonzero(actual != expected)),
        "inference_ms": result["inference_ms"],
    }
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    asyncio.run(verify())
