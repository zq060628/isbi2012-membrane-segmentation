"""Diagnose the two-view errors and evaluate a one-pass membrane mask."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import (
    binary_dilation, convolve, distance_transform_edt, gaussian_filter, maximum_filter,
)
from scipy.optimize import minimize
from scipy.special import expit, logit

from compare_isbi import load_model, mirrored, predict, score, summarize, verify_protocol, write_rows
from refine_isbi_precision import ADJACENCY, load_boundary, original_masks, rank_maps, rank_mask
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


AREA_FRACTIONS = (0.970, 0.980, 0.985, 0.990, 0.995, 1.000, 1.005, 1.010, 1.020)
BLENDS = (0.35, 0.65, 1.0)
FIT_TARGETS = {"native": (1, 0, 0), "wider": (0, 0.65, 0.35), "widest": (0, 0, 1)}
WIDTHS = ("native", "one_pixel_wider", "two_pixels_wider")
QUALITY = ("dice", "recall")


def diagnose(args):
    previous = args.output_dir / "precision_refinement"
    destination = args.output_dir / "single_pass"
    destination.mkdir(exist_ok=True)
    stored = json.loads((previous / "test_summary.json").read_text(encoding="utf-8"))
    profile = stored["selected_settings"]["validation_choice"]
    with (previous / "test_per_slice.csv").open(encoding="utf-8", newline="") as stream:
        historical = {
            (row["method"], int(row["slice"])): row for row in csv.DictReader(stream)
        }
    affected = [
        index for index in range(1, stored["test_slices"] + 1)
        if int(historical["validation_choice", index]["false_positive"])
        > int(historical["current_boundary", index]["false_positive"])
    ]
    images, labels = read_split(args.data_dir, "test")
    first = np.load(args.output_dir / "local_test_probabilities.npy", mmap_mode="r")
    selected = np.asarray(affected) - 1
    images, labels, first = images[selected], labels[selected], first[selected]
    boundary = load_boundary(args.output_dir)
    original = original_masks(first, boundary)
    averages = mirrored(load_model(args.checkpoint), images, first)
    rankings = rank_maps(averages, first, boundary, profile["scope"], profile["neighbor_weight"])
    revised = [rank_mask(ranking, profile["area_fraction"]) for ranking in rankings]
    for name, masks in (("current_boundary", original), ("validation_choice", revised)):
        for index, actual in zip(affected, score(masks, labels, 0.5), strict=True):
            for metric in ("false_positive", "false_negative", "dice", "precision", "recall"):
                if actual[metric] != float(historical[name, index][metric]):
                    raise ValueError(f"slice {index}: {name} does not reproduce {metric}")

    rows = []
    distances = ("up_to_1_px", "over_1_to_2_px", "over_2_to_4_px", "over_4_px")
    for index, image, label, old, new in zip(affected, images, labels, original, revised, strict=True):
        truth = label[0]
        distance = distance_transform_edt(~truth)
        bins = np.digitize(distance, [1, 2, 4], right=True)
        darkness = gaussian_filter(image[0], 3.0) - image[0]
        row = {"slice": index, "previous_fp": int((old & ~truth).sum()), "revised_fp": int((new & ~truth).sum())}
        row["net_fp"] = row["revised_fp"] - row["previous_fp"]
        for name, difference in (("added", new & ~old), ("removed", old & ~new)):
            false_positive = difference & ~truth
            row[f"{name}_fp"] = int(false_positive.sum())
            row[f"{name}_tp"] = int((difference & truth).sum())
            for column, count in zip(distances, np.bincount(bins[false_positive], minlength=4), strict=True):
                row[f"{name}_{column}"] = int(count)
            inside = false_positive[8:-8, 8:-8]
            row[f"{name}_on_image_border"] = row[f"{name}_fp"] - int(inside.sum())
            row[f"{name}_darkness_sum"] = float(darkness[false_positive].sum(dtype=np.float64))
        rows.append(row)

    with (destination / "diagnostic_per_slice.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    added = sum(row["added_fp"] for row in rows)
    removed = sum(row["removed_fp"] for row in rows)
    by_distance = {}
    for key in distances:
        new = sum(row[f"added_{key}"] for row in rows)
        gone = sum(row[f"removed_{key}"] for row in rows)
        by_distance[key] = {"added": new, "removed": gone, "net": new - gone}
    result = {
        "slices": affected,
        "reproduced_metric_rows": 2 * len(affected),
        "added_fp": added,
        "removed_fp": removed,
        "net_fp": added - removed,
        "net_tp": sum(row["added_tp"] - row["removed_tp"] for row in rows),
        "by_distance_to_annotation": by_distance,
        "border_px": 8,
        "border_net_fp": sum(row["added_on_image_border"] - row["removed_on_image_border"] for row in rows),
        "added_fp_mean_local_darkness": sum(row["added_darkness_sum"] for row in rows) / added,
        "removed_fp_mean_local_darkness": sum(row["removed_darkness_sum"] for row in rows) / removed,
        "worst_slices": [
            {key: row[key] for key in ("slice", "net_fp", "added_over_4_px", "removed_over_4_px")}
            for row in sorted(rows, key=lambda row: row["net_fp"], reverse=True)[:5]
        ],
    }
    write_json(destination / "diagnostic.json", result)
    print(f"DIAGNOSTIC {json.dumps(result)}", flush=True)


def label_widths(labels):
    widened = [labels]
    for _ in range(2):
        widened.append(np.stack([binary_dilation(label[0])[None] for label in widened[-1]]))
    return widened


def line_support(probability, width):
    horizontal = np.zeros((width, width), dtype=np.float32)
    horizontal[width // 2] = 1
    diagonal = np.eye(width, dtype=np.float32)
    response = np.zeros_like(probability)
    for direction in (horizontal, horizontal.T, diagonal, diagonal[:, ::-1]):
        np.maximum(response, convolve(probability, direction / width), out=response)
    return response


def contextual_features(image, probability):
    seeds = probability >= 0.5
    neighbor_seeds = convolve(seeds.astype(np.float32), ADJACENCY, mode="constant")
    near_seed = np.minimum(distance_transform_edt(~seeds), 8).astype(np.float32)
    gray = [gaussian_filter(image, sigma) for sigma in (1, 2, 5, 12)]
    return [
        probability, logit(np.clip(probability, 0.0001, 0.9999)),
        neighbor_seeds, near_seed,
        maximum_filter(probability, size=3), maximum_filter(probability, size=7),
        *(gaussian_filter(probability, sigma) for sigma in (0.85, 2, 4, 8, 16)),
        line_support(probability, 7), line_support(probability, 17),
        image, *gray,
        gray[1] - image, gray[2] - gray[0], gray[3] - gray[1],
    ]


def fit_context(images, labels, probabilities):
    rng = np.random.default_rng(2026)
    samples = []
    annotation_rows = []
    widths = label_widths(labels)
    for index, (image, probability) in enumerate(zip(images, probabilities, strict=True)):
        pixels = rng.choice(probability.size, 8000, replace=False)
        samples.append(np.column_stack([feature.ravel()[pixels] for feature in contextual_features(image[0], probability)]))
        annotation_rows.append(np.column_stack([truth[index].ravel()[pixels] for truth in widths]))
    samples = np.vstack(samples).astype(np.float64)
    annotations = np.vstack(annotation_rows).astype(np.float64)
    mean, scale = samples.mean(axis=0), samples.std(axis=0)
    samples -= mean
    samples /= scale
    models = {}
    penalty = 0.001
    for name, mix in FIT_TARGETS.items():
        targets = annotations @ mix

        def objective(params):
            coefficients, intercept = params[:-1], params[-1]
            logits = samples @ coefficients + intercept
            residual = expit(logits) - targets
            loss = np.mean(np.logaddexp(0, logits) - targets * logits)
            gradient = samples.T @ residual / len(samples)
            return loss + penalty * (coefficients @ coefficients) / 2, np.r_[
                gradient + penalty * coefficients, residual.mean(),
            ]

        fit = minimize(objective, np.zeros(samples.shape[1] + 1), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"{name} fit did not converge: {fit.message}")
        coefficients = fit.x[:-1] / scale
        models[name] = {
            "coefficients": coefficients.tolist(),
            "intercept": float(fit.x[-1] - mean @ coefficients),
        }
        print(f"FIT {name} slices={len(images)} sampled_pixels={len(samples)} loss={fit.fun:.6f}", flush=True)
    return models


def context_scores(features, model):
    logits = np.full_like(features[0], model["intercept"])
    for coefficient, feature in zip(model["coefficients"], features, strict=True):
        logits += np.float32(coefficient) * feature
    return expit(logits)


def mix_ranking(reference, calibrated, fraction):
    priority, candidates, locked, area = reference
    combined = (1 - fraction) * priority + fraction * calibrated.ravel()
    return combined, candidates, locked, area


def calibration_baselines(previous, labels, original, boundary):
    known = json.loads((previous / "validation.json").read_text(encoding="utf-8"))["profiles"]["validation_choice"]
    one_pass = original_masks(original, boundary)
    return [
        known["original_validation"],
        known["widened_validation"],
        summarize(score(one_pass, labels[2], 0.5)),
    ]


def select(args):
    destination = args.output_dir / "single_pass"
    destination.mkdir(exist_ok=True)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    target_widths = label_widths(labels[VALIDATION_SLICES])
    original = np.load(args.output_dir / "validation_probabilities.npy", mmap_mode="r")
    baselines = calibration_baselines(args.output_dir / "precision_refinement", target_widths, original, boundary)
    references = list(rank_maps(original, original, boundary, "whole", 0.04))

    fitted_path = destination / "context_models.json"
    fitted = fit_context(images[TRAIN_SLICES], labels[TRAIN_SLICES], predict(load_model(args.checkpoint), images[TRAIN_SLICES]))
    write_json(fitted_path, fitted)
    calibrated = {name: [] for name in fitted}
    for image, probability in zip(images[VALIDATION_SLICES], original, strict=True):
        features = contextual_features(image[0], probability)
        for name, model in fitted.items():
            calibrated[name].append(context_scores(features, model))
    candidates = []
    for name, blend in product(fitted, BLENDS):
        rankings = [
            mix_ranking(reference, priority, blend)
            for reference, priority in zip(references, calibrated[name], strict=True)
        ]
        for area in AREA_FRACTIONS:
            masks = [rank_mask(ranking, area) for ranking in rankings]
            results = [summarize(score(masks, truth, 0.5)) for truth in target_widths]
            worst_quality_change = min(
                current[metric] - base[metric]
                for current, base in zip(results, baselines, strict=True) for metric in QUALITY
            )
            candidates.append({
                "model": name, "blend": blend, "area_fraction": area,
                "validation": dict(zip(WIDTHS, results, strict=True)),
                "mean_precision": float(np.mean([row["precision"] for row in results])),
                "worst_quality_change": worst_quality_change,
                "retains_validation_quality": worst_quality_change >= -1e-12,
            })

    def order(row):
        passes = row["retains_validation_quality"]
        return passes, row["mean_precision"] if passes else row["worst_quality_change"]

    chosen = max(candidates, key=order)
    equal_area = max((row for row in candidates if row["area_fraction"] == 1), key=order)
    profiles = {"context_choice": chosen}
    if equal_area != chosen:
        profiles["context_equal_area"] = equal_area
    write_json(destination / "context_validation.json", {
        "fit": "train slices 1-24 only",
        "selection": "train slices 26-30, compare native and wider annotation conditions",
        "baselines": dict(zip(WIDTHS, baselines, strict=True)),
        "profiles": profiles,
        "candidates": candidates,
    })
    for name, profile in profiles.items():
        details = {key: value for key, value in profile.items() if key != "validation"}
        print(f"VALIDATION {name} {json.dumps(details)}", flush=True)


def evaluate(args):
    destination = args.output_dir / "single_pass"
    previous = args.output_dir / "precision_refinement"
    profiles = json.loads((destination / "context_validation.json").read_text(encoding="utf-8"))["profiles"]
    fitted = json.loads((destination / "context_models.json").read_text(encoding="utf-8"))
    stored = json.loads((previous / "test_summary.json").read_text(encoding="utf-8"))
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "test")
    if len(labels) != stored["test_slices"]:
        raise ValueError("test volume has a different slice count")
    probabilities = np.load(args.output_dir / "local_test_probabilities.npy", mmap_mode="r")
    checked = next(predict(load_model(args.checkpoint), images[:1]))
    if not np.array_equal(checked, probabilities[0]):
        raise ValueError("direct one-pass inference did not reproduce the cached probability map")
    print(f"CHECK same {len(labels)} test slices and scorer; direct one-pass map reproduced on slice 1.", flush=True)

    started = perf_counter()
    predictions = {name: [] for name in profiles}
    selections = {profile["model"] for profile in profiles.values()}
    for image, reference in zip(images, rank_maps(probabilities, probabilities, boundary, "whole", 0.04), strict=True):
        index = len(next(iter(predictions.values())))
        features = contextual_features(image[0], probabilities[index])
        calibrated = {name: context_scores(features, fitted[name]) for name in selections}
        for name, profile in profiles.items():
            mixed = mix_ranking(reference, calibrated[profile["model"]], profile["blend"])
            predictions[name].append(rank_mask(mixed, profile["area_fraction"]))
    cases = {method: score(masks, labels, 0.5) for method, masks in predictions.items()}
    write_rows(destination / "context_test_per_slice.csv", cases)
    baseline = stored["metrics"]["validation_choice"]
    result = {name: summarize(rows) for name, rows in cases.items()}
    for metrics in result.values():
        metrics["comparison"] = {key: metrics[key] - baseline[key] for key in (*QUALITY, "precision", "false_positive")}
        metrics["target_met"] = (
            metrics["precision"] > 0.90 and metrics["dice"] >= baseline["dice"]
            and metrics["recall"] >= baseline["recall"]
        )
    write_json(destination / "context_test.json", {
        "test_slices": len(labels),
        "model_forwards_per_slice": 1,
        "postprocess_seconds": perf_counter() - started,
        "two_view_baseline": baseline,
        "metrics": result,
    })
    for name, metrics in result.items():
        print(f"TEST {name} {json.dumps(metrics)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("diagnose").set_defaults(run=diagnose)
    commands.add_parser("select").set_defaults(run=select)
    commands.add_parser("evaluate").set_defaults(run=evaluate)
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
