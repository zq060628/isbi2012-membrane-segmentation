"""Recompute the web models' per-slice scores from the packaged images and masks."""

import argparse
import asyncio
import csv
import json
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image

from demo_server import DATASET_ROOT, ISBI_RUNS, PERFORMANCE_ROOT, app, lifespan
from train import SCORES, measure_mask


NOTES = {
    "isbi2012": "官方二值膜标注，逐片计算后取平均。排序模型开发时分析过该卷的误差，仍需在新数据上验证。",
    "gerhard": "公开二值膜标注，中心 512 × 512 像素。Stack 2 公开数据仅含原图。",
}


def image_path(route):
    return DATASET_ROOT / route.removeprefix("/api/dataset-images/")


def evaluate(dataset, predictors):
    key = dataset["id"]
    # Only the first volume is scored. The second is a gap slice or an unlabelled stack.
    volume = dataset["volumes"][0]
    rows = []
    timings = {model: [] for model in predictors}
    for index, item in enumerate(volume["slices"], 1):
        with Image.open(image_path(item["image"])) as original:
            image = np.asarray(original, dtype=np.float32)[None] / 255.0
        with Image.open(image_path(item["mask"])) as label:
            truth = np.asarray(label) >= 128
        for model, predict in predictors.items():
            start = perf_counter()
            prediction = predict(image)
            timings[model].append((perf_counter() - start) * 1000)
            rows.append({"image": image_path(item["image"]).name, "model": model,
                         **measure_mask(prediction, truth)})
        if index % 10 == 0:
            print(f"EVALUATE {key} slices={index}", flush=True)

    scores = {}
    if key == "isbi2012":
        # The separate BCE control was measured on Ascend and is labelled as such in the UI.
        path = ISBI_RUNS / "modelarts/bce/evaluation/summary.json"
        control = json.loads(path.read_text(encoding="utf-8"))
        scores["bce"] = {metric: control[f"mean_{metric}"] for metric in SCORES}
    for model in predictors:
        values = [row for row in rows if row["model"] == model]
        scores[model] = {metric: mean(row[metric] for row in values) for metric in SCORES}
        print(f"{key} {model} n={len(values)} "
              + " ".join(f"{name}={value:.6f}" for name, value in scores[model].items())
              + f" median_ms={median(timings[model]):.1f}", flush=True)

    profile = {"name": volume["name"], "slices": len(volume["slices"]),
               "note": NOTES[key], "models": scores}
    PERFORMANCE_ROOT.mkdir(parents=True, exist_ok=True)
    with (PERFORMANCE_ROOT / f"{key}.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["image", "model", *SCORES])
        writer.writeheader()
        writer.writerows(rows)
    path = PERFORMANCE_ROOT / f"{key}.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps({"profiles": [profile]}, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    pending.replace(path)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=tuple(NOTES))
    args = parser.parse_args()
    catalog = json.loads((DATASET_ROOT / "catalog.json").read_text(encoding="utf-8"))
    datasets = {dataset["id"]: dataset for dataset in catalog["datasets"]}
    async with lifespan(app):
        for key in args.datasets:
            evaluate(datasets[key], app.state.models)


if __name__ == "__main__":
    asyncio.run(main())

