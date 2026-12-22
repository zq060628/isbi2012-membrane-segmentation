"""Validate membrane ranking changes, then score fixed profiles on the original test volume."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, convolve

from compare_isbi import load_model, predict, score, summarize, verify_protocol, write_rows
from train import VALIDATION_SLICES, read_split, recover_boundary, write_json


ORIENTATIONS = (
    (0, False), (0, True), (2, False), (2, True),
    (1, False), (1, True), (3, False), (3, True),
)
VIEW_COUNTS = (1, 2, 4, 8)
NEIGHBOR_WEIGHTS = (0.0, 0.04)
AREA_FRACTIONS = (1.0, 0.995, 0.99)
ADJACENCY = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.uint8)
QUALITY = ("precision", "dice", "recall")
EPSILON = 1e-12


def orient(image, turns, flip):
    rotated = np.rot90(image, turns, axes=(-2, -1))
    return rotated[..., ::-1] if flip else rotated


def unorient(image, turns, flip):
    restored = image[..., ::-1] if flip else image
    return np.rot90(restored, -turns, axes=(-2, -1))


def consensus(model, images, original, view_counts):
    wanted = set(view_counts)
    averages = {1: original} if 1 in wanted else {}
    accumulated = np.array(original, dtype=np.float32, copy=True)
    for count, (turns, flip) in enumerate(ORIENTATIONS[1:max(wanted)], 2):
        transformed = (orient(image, turns, flip) for image in images)
        for index, probability in enumerate(predict(model, transformed)):
            accumulated[index] += unorient(probability, turns, flip)
        if count in wanted:
            averages[count] = accumulated / count
    return averages


def rank_maps(probabilities, original, boundary, scope, neighbor_weight):
    weak = boundary["weak_probability"]
    for probability, first in zip(probabilities, original, strict=True):
        original_mask = recover_boundary(first, boundary["radius"], weak)
        consensus_seeds = probability >= 0.5
        support = convolve(consensus_seeds.astype(np.uint8), ADJACENCY, mode="constant", cval=0)
        priority = probability + (0.5 - weak) * (support > 0)
        priority += neighbor_weight * np.maximum(support.astype(np.float32) - 1, 0)
        locked = first >= 0.5 if scope == "edge" else np.zeros_like(original_mask)
        if scope == "edge":
            candidates = np.flatnonzero(binary_dilation(locked, iterations=2) & ~locked)
        else:
            candidates = np.arange(priority.size)
        yield priority.ravel(), candidates, locked, int(original_mask.sum())


def rank_mask(ranking, fraction):
    priority, candidates, locked, original_area = ranking
    result = locked.ravel().copy()
    additional = max(round(original_area * fraction) - int(result.sum()), 0)
    if additional > len(candidates):
        raise ValueError("the selected support region cannot accommodate the membrane area")
    if additional:
        scores = priority[candidates]
        best = np.argpartition(scores, -additional)[-additional:]
        result[candidates[best]] = True
    return result.reshape(locked.shape)


def load_boundary(output_dir):
    path = output_dir / "boundary.json"
    return json.loads(path.read_text(encoding="utf-8"))["selected_on_validation"]


def original_masks(probabilities, boundary):
    return [
        recover_boundary(probability, boundary["radius"], boundary["weak_probability"])
        for probability in probabilities
    ]


def compare_validation(masks, labels, thick, baseline):
    clean_metrics = summarize(score(masks, labels, 0.5))
    thick_metrics = summarize(score(masks, thick, 0.5))
    differences = [
        current[metric] - base[metric]
        for current, base in zip((clean_metrics, thick_metrics), baseline, strict=True)
        for metric in QUALITY
    ]
    return {
        "original_validation": clean_metrics,
        "widened_validation": thick_metrics,
        "mean_precision": (clean_metrics["precision"] + thick_metrics["precision"]) / 2,
        "worst_metric_change": min(differences),
        "retains_validation_quality": min(differences) >= -EPSILON,
    }


def select(args):
    directory = args.output_dir / "precision_refinement"
    directory.mkdir()
    boundary = load_boundary(args.output_dir)
    write_json(directory / "protocol.json", {
        "validation": "original five held-out training slices and their one-pixel wider labels",
        "test": "the same 30 512x512 slices and scorer from matched_control",
        "baseline": {"radius": boundary["radius"], "weak_probability": boundary["weak_probability"]},
        "view_counts": VIEW_COUNTS,
        "scopes": ["whole", "edge"],
        "neighbor_weights": NEIGHBOR_WEIGHTS,
        "area_fractions": AREA_FRACTIONS,
        "selection": "maximize mean validation precision among profiles retaining Dice, precision and recall in both validation conditions",
        "also_evaluate": "best validation profile preserving per-slice membrane area, if distinct",
        "success": "higher test precision, fewer false positives, Dice and recall at least the current baseline",
    })
    images, targets = read_split(args.data_dir, "train")
    images, labels = images[VALIDATION_SLICES], targets[VALIDATION_SLICES]
    original = np.load(args.output_dir / "validation_probabilities.npy", mmap_mode="r")
    thick = np.stack([binary_dilation(label[0])[None] for label in labels])
    baseline_masks = original_masks(original, boundary)
    baseline = [summarize(score(baseline_masks, truth, 0.5)) for truth in (labels, thick)]
    averages = consensus(load_model(args.checkpoint), images, original, VIEW_COUNTS)
    print("Validation inference complete: five slices, up to eight views.", flush=True)

    rows = []
    for views, scope, weight in product(VIEW_COUNTS, ("whole", "edge"), NEIGHBOR_WEIGHTS):
        rankings = list(rank_maps(averages[views], original, boundary, scope, weight))
        for fraction in AREA_FRACTIONS:
            masks = [rank_mask(ranking, fraction) for ranking in rankings]
            metrics = compare_validation(masks, labels, thick, baseline)
            rows.append({
                "views": views, "scope": scope, "neighbor_weight": weight,
                "area_fraction": fraction, **metrics,
            })

    def order(row):
        return (
            row["retains_validation_quality"],
            row["mean_precision"] if row["retains_validation_quality"] else row["worst_metric_change"],
            row["worst_metric_change"],
            -row["views"],
        )

    current_precision = sum(item["precision"] for item in baseline) / 2
    precision_gain = [row for row in rows if row["mean_precision"] > current_precision + EPSILON]
    if not precision_gain:
        raise RuntimeError("no candidate improved mean validation precision")
    chosen = max(precision_gain, key=order)
    equal_area = max((row for row in precision_gain if row["area_fraction"] == 1.0), key=order, default=None)
    profiles = {"validation_choice": chosen}
    if equal_area is not None and equal_area != chosen:
        profiles["equal_area_choice"] = equal_area
    write_json(directory / "validation.json", {
        "original_baseline": baseline[0],
        "widened_baseline": baseline[1],
        "profiles": profiles,
        "candidates": rows,
    })
    for name, profile in profiles.items():
        settings = {key: profile[key] for key in (
            "views", "scope", "neighbor_weight", "area_fraction",
            "mean_precision", "worst_metric_change", "retains_validation_quality",
        )}
        print(f"VALIDATION {name} {json.dumps(settings)}", flush=True)


def evaluate(args):
    directory = args.output_dir / "precision_refinement"
    selection = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
    profiles = selection["profiles"]
    boundary = load_boundary(args.output_dir)
    original = np.load(args.output_dir / "local_test_probabilities.npy", mmap_mode="r")
    images, targets = read_split(args.data_dir, "test")
    started = perf_counter()
    averages = consensus(load_model(args.checkpoint), images, original, {row["views"] for row in profiles.values()})
    inference_seconds = perf_counter() - started

    cases = {"current_boundary": score(original_masks(original, boundary), targets, 0.5)}
    for name, row in profiles.items():
        rankings = rank_maps(averages[row["views"]], original, boundary, row["scope"], row["neighbor_weight"])
        masks = [rank_mask(ranking, row["area_fraction"]) for ranking in rankings]
        cases[name] = score(masks, targets, 0.5)
        Image.fromarray(masks[0].astype(np.uint8) * 255).save(directory / f"{name}_slice01.png")

    write_rows(directory / "test_per_slice.csv", cases)
    results = {method: summarize(rows) for method, rows in cases.items()}
    baseline = results["current_boundary"]
    for method, metrics in results.items():
        metrics["pixel_accuracy"] = 1 - (metrics["false_positive"] + metrics["false_negative"]) / (512 * 512)
        if method != "current_boundary":
            metrics["passes_user_target"] = (
                metrics["precision"] > baseline["precision"]
                and metrics["false_positive"] < baseline["false_positive"]
                and metrics["dice"] >= baseline["dice"]
                and metrics["recall"] >= baseline["recall"]
            )
    write_json(directory / "test_summary.json", {
        "test_slices": len(targets), "additional_inference_seconds": inference_seconds,
        "selected_settings": profiles, "metrics": results,
    })
    for method, metrics in results.items():
        print(f"TEST {method} {json.dumps(metrics)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("select").set_defaults(run=select)
    commands.add_parser("evaluate").set_defaults(run=evaluate)
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
