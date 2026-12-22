"""Select higher-precision one-forward ISBI masks on the training volume."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from PIL import Image
from scipy.ndimage import affine_transform, distance_transform_edt, gaussian_filter, label
from scipy.optimize import minimize
from scipy.special import expit

from compare_isbi import load_model, predict, score, sha256, summarize, verify_protocol, write_rows
from finetune_isbi_single_pass import resolve_context
from refine_isbi_precision import load_boundary, rank_maps, rank_mask
from refine_isbi_single_pass import (
    QUALITY, WIDTHS, context_scores, contextual_features, label_widths, line_support, mix_ranking,
)
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


BLENDS = (0.25, 0.50, 0.75, 1.0)
AREA_FACTORS = (0.94, 0.96, 0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.04, 1.06)
STRESS = WIDTHS[2]
STAGES = (24, 60, 120)
PATCH = 224
FINETUNE_AREAS = (0.80, 0.83, 0.85, 0.87, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.96, 0.99, 1.02, 1.05)
INPUT_PROFILES = {
    "reflect": (512, 32, 0.0),
    "smooth_texture": (512, 16, 0.9),
    "sharpen_boundary": (512, 16, -0.45),
    "resize_448": (448, 16, 0.0),
    "resize_384": (384, 16, 0.0),
    "resize_576": (576, 16, 0.0),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell_size_nearby(interior):
    regions, _ = label(interior)
    counts = np.bincount(regions.ravel())
    counts[0] = 0
    nearest = distance_transform_edt(~interior, return_distances=False, return_indices=True)
    return np.log1p(counts[regions[tuple(nearest)]]).astype(np.float32)


def region_features(image, probability, source_features, current_priority):
    # Small enclosed interiors and isolated confident fragments can look like a membrane locally.
    confident, _ = label(probability >= 0.70)
    counts = np.bincount(confident.ravel())
    larger_fragments = (counts[confident] >= 96) & (confident != 0)
    distance_to_fragment = np.minimum(distance_transform_edt(~larger_fragments), 16).astype(np.float32)
    p_blur = source_features[7]
    gradient_y, gradient_x = np.gradient(p_blur)
    energy_y = gaussian_filter(gradient_y * gradient_y, 6)
    energy_x = gaussian_filter(gradient_x * gradient_x, 6)
    covariance = gaussian_filter(gradient_y * gradient_x, 6)
    coherence = np.hypot(energy_y - energy_x, 2 * covariance) / (energy_y + energy_x + 1e-5)
    local_mean = source_features[17]
    local_variance = gaussian_filter((image - local_mean) ** 2, 12)
    relative_gray = (source_features[15] - local_mean) / (0.02 + np.sqrt(local_variance))
    return [
        *source_features, current_priority, distance_to_fragment,
        cell_size_nearby(probability < 0.30), cell_size_nearby(probability < 0.52),
        coherence, energy_y + energy_x, relative_gray, line_support(probability, 33),
        gaussian_filter(probability, 28),
    ]


def current_rankings(image, probability, boundary, current_context):
    reference = next(rank_maps([probability], [probability], boundary, "whole", 0.04))
    first = contextual_features(image[0], probability)
    ranking = mix_ranking(reference, context_scores(first, current_context), 0.65)
    return reference, ranking, first


def build_features(image, probability, boundary, current_context):
    _, ranking, first = current_rankings(image, probability, boundary, current_context)
    return ranking, region_features(image[0], probability, first, ranking[0].reshape(probability.shape))


def fit_models(images, labels, probabilities, boundary, current_context):
    rng = np.random.default_rng(44901)
    feature_rows, truth_rows, negative_rows = [], [], []
    widths = label_widths(labels)
    for index, (image, probability) in enumerate(zip(images, probabilities, strict=True)):
        _, features = build_features(image, probability, boundary, current_context)
        pixels = rng.choice(probability.size, 7200, replace=False)
        feature_rows.append(np.column_stack([feature.ravel()[pixels] for feature in features]))
        truth_rows.append(np.column_stack([truth[index].ravel()[pixels] for truth in widths[1:]]))
        far = distance_transform_edt(~labels[index, 0]) > 4
        negative_rows.append((far * probability ** 2).ravel()[pixels])
    samples = np.vstack(feature_rows).astype(np.float64)
    targets = np.vstack(truth_rows)
    distant_negatives = np.concatenate(negative_rows)
    mean, scale = samples.mean(axis=0), samples.std(axis=0)
    samples -= mean
    samples /= scale
    models = {}
    penalty = 0.002
    for name, target, weights in (
        ("regions", targets[:, 1], np.ones(len(samples))),
        ("hard_negatives", 0.20 * targets[:, 0] + 0.80 * targets[:, 1], 1 + 2.5 * distant_negatives),
    ):
        weights = weights / weights.sum()

        def objective(params):
            coefficients, intercept = params[:-1], params[-1]
            logits = samples @ coefficients + intercept
            residual = weights * (expit(logits) - target)
            loss = weights @ (np.logaddexp(0, logits) - target * logits)
            return loss + penalty * (coefficients @ coefficients) / 2, np.r_[
                samples.T @ residual + penalty * coefficients, residual.sum(),
            ]

        fitted = minimize(objective, np.zeros(samples.shape[1] + 1), jac=True, method="L-BFGS-B")
        if not fitted.success:
            raise RuntimeError(f"{name} fit did not converge: {fitted.message}")
        coefficients = fitted.x[:-1] / scale
        models[name] = {
            "coefficients": coefficients.tolist(),
            "intercept": float(fitted.x[-1] - mean @ coefficients),
        }
        print(f"FIT {name} slices={len(images)} pixels={len(samples)} loss={fitted.fun:.6f}", flush=True)
    return models


def masks_for_rankings(rankings, amount):
    return [rank_mask(ranking, amount) for ranking in rankings]


def validation_metrics(masks, widths):
    return {name: summarize(score(masks, labels, 0.5)) for name, labels in zip(WIDTHS, widths, strict=True)}


def quality_delta(result, reference, widths):
    return min(result[width][metric] - reference[width][metric] for width in widths for metric in QUALITY)


def load_previous(args):
    previous = args.output_dir / "single_pass"
    profile = read_json(previous / "finetune_precision_validation.json")["selected_profile"]
    checkpoint = previous / profile["checkpoint"]
    if sha256(checkpoint) != profile["sha256"]:
        raise ValueError("current checkpoint does not match the previous experiment")
    _, context = resolve_context(previous)
    return profile, checkpoint, context


def select(args):
    destination = args.output_dir / "high_precision"
    destination.mkdir(exist_ok=True)
    previous, checkpoint, current_context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    model = load_model(checkpoint)
    fitted = fit_models(images[TRAIN_SLICES], labels[TRAIN_SLICES],
                        predict(model, images[TRAIN_SLICES]), boundary, current_context)
    validation_images = images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    rankings = []
    scores = {name: [] for name in fitted}
    for image, probability in zip(validation_images, predict(model, validation_images), strict=True):
        ranking, features = build_features(image, probability, boundary, current_context)
        rankings.append(ranking)
        for name, coefficients in fitted.items():
            scores[name].append(context_scores(features, coefficients))
    current = validation_metrics(masks_for_rankings(rankings, previous["area_fraction"]), widths)
    for width in WIDTHS:
        if any(abs(current[width][metric] - previous["validation"][width][metric]) > 1e-12 for metric in QUALITY):
            raise ValueError(f"current validation quality did not reproduce for {width}")
    print("CHECK previous model reproduced on 5 validation slices.", flush=True)
    candidates = []
    for name, blend in product(fitted, BLENDS):
        adjusted = [mix_ranking(ranking, priority, blend) for ranking, priority in zip(rankings, scores[name], strict=True)]
        for factor in AREA_FACTORS:
            amount = previous["area_fraction"] * factor
            metrics = validation_metrics(masks_for_rankings(adjusted, amount), widths)
            candidates.append({
                "model": name, "blend": blend, "area_fraction": amount, "validation": metrics,
                "wider_quality_change": quality_delta(metrics, current, WIDTHS[1:]),
                "stress_quality_change": quality_delta(metrics, current, (STRESS,)),
            })

    profiles = {}
    for method, guard in (("guard_both_widths", "wider_quality_change"), ("guard_two_pixel_width", "stress_quality_change")):
        viable = [row for row in candidates if row[guard] >= -1e-12]
        if viable:
            choice = max(viable, key=lambda row: row["validation"][STRESS]["precision"])
            if choice not in profiles.values():
                profiles[method] = choice
                p = choice["validation"][STRESS]["precision"]
                r = choice["validation"][STRESS]["recall"]
                print(f"SELECT {method} model={choice['model']} blend={choice['blend']:.2f} "
                      f"area={choice['area_fraction']:.4f} val_precision={p:.6f} val_recall={r:.6f}", flush=True)
    write_json(destination / "region_validation.json", {
        "fit_slices": "1-24", "validation_slices": "26-30",
        "selection": "maximize precision against wider validation masks subject to current Dice and recall",
        "current": current, "fitted": fitted, "profiles": profiles, "candidates": candidates,
    })


def test_comparison(args, rows):
    current = read_json(args.output_dir / "single_pass" / "finetune_precision_test.json")["metrics"]
    target = read_json(args.output_dir / "baseline.json")["open_keras_unet"]["precision"]
    metrics = summarize(rows)
    return {
        **metrics,
        "delta_current": {key: metrics[key] - current[key] for key in ("precision", *QUALITY, "false_positive")},
        "precision_gap_to_open_unet": metrics["precision"] - target,
        "target_met": metrics["precision"] > target and all(metrics[key] >= current[key] for key in QUALITY),
    }


def evaluate(args):
    destination = args.output_dir / "high_precision"
    validation = read_json(destination / "region_validation.json")
    profiles = validation["profiles"]
    if not profiles:
        raise ValueError("no region candidate retained validation Dice and recall")
    _, checkpoint, current_context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    masks = {name: [] for name in profiles}
    used_models = {profile["model"] for profile in profiles.values()}
    started = perf_counter()
    for image, probability in zip(images, predict(load_model(checkpoint), images), strict=True):
        ranking, features = build_features(image, probability, boundary, current_context)
        scores = {name: context_scores(features, validation["fitted"][name]) for name in used_models}
        for name, profile in profiles.items():
            adjusted = mix_ranking(ranking, scores[profile["model"]], profile["blend"])
            masks[name].append(rank_mask(adjusted, profile["area_fraction"]))
    cases = {name: score(predictions, targets, 0.5) for name, predictions in masks.items()}
    write_rows(destination / "region_test_per_slice.csv", cases)
    results = {name: test_comparison(args, rows) for name, rows in cases.items()}
    write_json(destination / "region_test.json", {
        "test_slices": len(targets), "model_forwards_per_slice": 1,
        "inference_seconds": perf_counter() - started, "metrics": results,
    })
    for name, metrics in results.items():
        print(f"TEST {name} {json.dumps(metrics)}", flush=True)


class PrecisionRecallLoss(nn.Cell):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def construct(self, logits, labels):
        logits = logits[:, :, 20:-20, 20:-20]
        intended = labels[:, :1, 20:-20, 20:-20]
        far = labels[:, 1:, 20:-20, 20:-20]
        prediction = ops.sigmoid(logits)
        weights = 1 + 7 * far * ops.square(ops.stop_gradient(prediction))
        cross_entropy = ops.mean(weights * self.bce(logits, intended))
        overlap = 2 * ops.sum(prediction * intended) / ops.sum(prediction + intended)
        return cross_entropy + 0.45 * (1 - overlap)


def training_examples(images, labels):
    distance = np.stack([distance_transform_edt(~truth[0]) for truth in labels])
    soft = np.interp(distance, [0, 1, 2, 3, 4], [1.0, 0.72, 0.43, 0.12, 0.0])
    fields = np.concatenate([images, soft[:, None].astype(np.float32), (distance[:, None] > 3.5)], axis=1)
    rng = np.random.default_rng(50927)
    center = np.full(2, (PATCH - 1) / 2)
    for _ in range(max(STAGES)):
        index = int(rng.integers(len(fields)))
        top, left = rng.integers(0, images.shape[-1] - PATCH + 1, size=2)
        patch = fields[index, :, top:top + PATCH, left:left + PATCH]
        patch = np.rot90(patch, int(rng.integers(4)), axes=(-2, -1))
        if rng.integers(2):
            patch = patch[..., ::-1]
        angle = rng.uniform(-0.25, 0.25)
        sin, cos = np.sin(angle), np.cos(angle)
        rotation = np.array([[cos, -sin], [sin, cos]]) / rng.uniform(0.89, 1.12)
        offset = center - rotation @ center
        transformed = np.stack([
            affine_transform(channel, rotation, offset=offset, order=1, mode="reflect")
            for channel in patch
        ])
        intensity = transformed[None, :1]
        intensity = (intensity ** rng.uniform(0.80, 1.20) - 0.5) * rng.uniform(0.90, 1.10) + 0.5
        intensity = np.clip(intensity + rng.uniform(-0.035, 0.035), 0, 1)
        yield Tensor(intensity), Tensor(transformed[None, 1:])


def stage_rankings(images, probabilities, boundary, context):
    for image, probability in zip(images, probabilities, strict=True):
        ordinary, contextual, _ = current_rankings(image, probability, boundary, context)
        yield {"probability_and_neighbors": ordinary, "current_context": contextual}


def fine_tune(args):
    destination = args.output_dir / "high_precision"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    validation_images = images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    ms.set_seed(50927)
    model = load_model(checkpoint)
    for _, layer in model.cells_and_names():
        if isinstance(layer, nn.BatchNorm2d):
            layer.use_batch_statistics = False
    optimizer = nn.Adam(model.trainable_params(), learning_rate=0.00003)
    step_model = nn.TrainOneStepCell(nn.WithLossCell(model, PrecisionRecallLoss()), optimizer)
    step_model.set_train(True)
    checkpoints, candidates, losses = {}, [], []
    started = perf_counter()
    for step, (image, targets) in enumerate(training_examples(images[TRAIN_SLICES], labels[TRAIN_SLICES]), 1):
        loss = float(step_model(image, targets).asnumpy())
        if not np.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        losses.append(loss)
        if step not in STAGES:
            continue
        model.set_train(False)
        cases = list(stage_rankings(validation_images, predict(model, validation_images), boundary, context))
        stage = []
        for method, area in product(cases[0], FINETUNE_AREAS):
            masks = masks_for_rankings([rankings[method] for rankings in cases], area)
            metrics = validation_metrics(masks, widths)
            stage.append({
                "step": step, "method": method, "area_fraction": area, "validation": metrics,
                "wider_quality_change": quality_delta(metrics, previous["validation"], WIDTHS[1:]),
                "stress_quality_change": quality_delta(metrics, previous["validation"], (STRESS,)),
            })
        candidates.extend(stage)
        stage_path = destination / f"precision_step_{step:03}.ckpt"
        ms.save_checkpoint(model, str(stage_path))
        checkpoints[step] = stage_path
        viable = [row for row in stage if row["stress_quality_change"] >= -1e-12]
        best = max((row["validation"][STRESS]["precision"] for row in viable), default=float("nan"))
        print(f"TRAIN step={step} loss={np.mean(losses[-24:]):.6f} best_guarded_val_precision={best:.6f} "
              f"seconds={perf_counter() - started:.2f}", flush=True)
        step_model.set_train(True)

    profiles = {}
    chosen_steps = []
    for name, guard in (("fit_guard_both_widths", "wider_quality_change"), ("fit_guard_two_pixel_width", "stress_quality_change")):
        viable = [row for row in candidates if row[guard] >= -1e-12]
        if viable:
            choice = max(viable, key=lambda row: row["validation"][STRESS]["precision"])
            if choice not in chosen_steps:
                path = checkpoints[choice["step"]]
                profiles[name] = {**choice, "checkpoint": path.name, "sha256": sha256(path)}
                chosen_steps.append(choice)
                print(f"SELECT {name} step={choice['step']} method={choice['method']} area={choice['area_fraction']:.3f} "
                      f"val_precision={choice['validation'][STRESS]['precision']:.6f} "
                      f"val_recall={choice['validation'][STRESS]['recall']:.6f}", flush=True)
    write_json(destination / "fit_validation.json", {
        "fit_slices": "1-24", "validation_slices": "26-30", "profiles": profiles,
        "candidates": candidates, "losses": losses,
    })


def evaluate_fitted(args):
    destination = args.output_dir / "high_precision"
    profiles = read_json(destination / "fit_validation.json")["profiles"]
    if not profiles:
        raise ValueError("no tuned checkpoint retained validation Dice and recall")
    _, _, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    cases = {}
    started = perf_counter()
    for checkpoint_name in dict.fromkeys(row["checkpoint"] for row in profiles.values()):
        group = {name: row for name, row in profiles.items() if row["checkpoint"] == checkpoint_name}
        checkpoint = destination / checkpoint_name
        digest = sha256(checkpoint)
        if any(digest != row["sha256"] for row in group.values()):
            raise ValueError(f"validation checkpoint changed: {checkpoint_name}")
        masks = {name: [] for name in group}
        for rankings in stage_rankings(images, predict(load_model(checkpoint), images), boundary, context):
            for name, row in group.items():
                masks[name].append(rank_mask(rankings[row["method"]], row["area_fraction"]))
        for name, predictions in masks.items():
            cases[name] = score(predictions, targets, 0.5)
    write_rows(destination / "fit_test_per_slice.csv", cases)
    metrics = {name: test_comparison(args, rows) for name, rows in cases.items()}
    write_json(destination / "fit_test.json", {
        "test_slices": len(targets), "model_forwards_per_slice": 1, "seconds": perf_counter() - started,
        "metrics": metrics,
    })
    for name, result in metrics.items():
        print(f"TEST {name} {json.dumps(result)}", flush=True)


def input_probabilities(model, images, profile):
    size, padding, filter_strength = INPUT_PROFILES[profile]

    def prepare(image):
        source = image[0]
        if filter_strength > 0:
            source = gaussian_filter(source, filter_strength)
        if filter_strength < 0:
            source = np.clip(source - filter_strength * (source - gaussian_filter(source, 2)), 0, 1)
        if size != source.shape[-1]:
            source = np.asarray(Image.fromarray(source).resize((size, size), Image.Resampling.BICUBIC))
        return np.pad(source, padding, mode="reflect")[None]

    shape = tuple(reversed(images.shape[-2:]))
    for probability in predict(model, (prepare(image) for image in images)):
        cropped = probability[padding:-padding, padding:-padding]
        if (size, size) != shape:
            cropped = np.asarray(Image.fromarray(cropped).resize(shape, Image.Resampling.BILINEAR))
        yield cropped


def select_input(args):
    destination = args.output_dir / "high_precision"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    images = images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    model = load_model(checkpoint)
    candidates = []
    for name in INPUT_PROFILES:
        fields = list(stage_rankings(images, input_probabilities(model, images, name), boundary, context))
        for method, area in product(fields[0], FINETUNE_AREAS):
            masks = masks_for_rankings([field[method] for field in fields], area)
            metrics = validation_metrics(masks, widths)
            candidates.append({
                "input_profile": name, "method": method, "area_fraction": area, "validation": metrics,
                "wider_quality_change": quality_delta(metrics, previous["validation"], WIDTHS[1:]),
                "stress_quality_change": quality_delta(metrics, previous["validation"], (STRESS,)),
            })
    profiles = {}
    for name, quality in (("input_guard_both_widths", "wider_quality_change"), ("input_guard_two_pixel_width", "stress_quality_change")):
        viable = [row for row in candidates if row[quality] >= -1e-12
                  and row["validation"][STRESS]["precision"] > previous["validation"][STRESS]["precision"]]
        if viable:
            choice = max(viable, key=lambda row: row["validation"][STRESS]["precision"])
            if choice not in profiles.values():
                profiles[name] = choice
                print(f"SELECT {name} input={choice['input_profile']} method={choice['method']} "
                      f"area={choice['area_fraction']:.3f} "
                      f"val_precision={choice['validation'][STRESS]['precision']:.6f} "
                      f"val_recall={choice['validation'][STRESS]['recall']:.6f}", flush=True)
    if not profiles:
        print("VALIDATION no input profile improved precision under the quality floors", flush=True)
    write_json(destination / "input_validation.json", {
        "validation_slices": "26-30", "profiles": profiles, "candidates": candidates,
    })


def evaluate_input(args):
    destination = args.output_dir / "high_precision"
    profiles = read_json(destination / "input_validation.json")["profiles"]
    if not profiles:
        return
    _, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    model = load_model(checkpoint)
    cases = {}
    started = perf_counter()
    for input_name in dict.fromkeys(row["input_profile"] for row in profiles.values()):
        group = {name: row for name, row in profiles.items() if row["input_profile"] == input_name}
        masks = {name: [] for name in group}
        for fields in stage_rankings(images, input_probabilities(model, images, input_name), boundary, context):
            for name, row in group.items():
                masks[name].append(rank_mask(fields[row["method"]], row["area_fraction"]))
        for name, predictions in masks.items():
            cases[name] = score(predictions, targets, 0.5)
    write_rows(destination / "input_test_per_slice.csv", cases)
    metrics = {name: test_comparison(args, rows) for name, rows in cases.items()}
    write_json(destination / "input_test.json", {
        "test_slices": len(targets), "model_forwards_per_slice": 1, "seconds": perf_counter() - started,
        "metrics": metrics,
    })
    for name, result in metrics.items():
        print(f"TEST {name} {json.dumps(result)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("select").set_defaults(run=select)
    commands.add_parser("evaluate").set_defaults(run=evaluate)
    commands.add_parser("fine-tune").set_defaults(run=fine_tune)
    commands.add_parser("evaluate-fitted").set_defaults(run=evaluate_fitted)
    commands.add_parser("select-input").set_defaults(run=select_input)
    commands.add_parser("evaluate-input").set_defaults(run=evaluate_input)
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
