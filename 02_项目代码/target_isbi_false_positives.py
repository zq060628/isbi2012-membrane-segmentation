"""Compare matched membrane errors and test targeted single-forward corrections."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates, shift
from scipy.optimize import minimize
from scipy.special import expit

from compare_isbi import (
    load_model, predict, reference_probabilities, score, sha256, verify_protocol, verify_reference, write_rows,
)
from refine_isbi_high_precision import (
    current_rankings, load_previous, quality_delta, read_json, test_comparison, validation_metrics,
)
from refine_isbi_precision import load_boundary, orient, rank_mask, unorient
from refine_isbi_single_pass import WIDTHS, context_scores, label_widths
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


DISTANCE_BINS = (1, 2, 4, 8)
DISTANCE_NAMES = ("within_1", "1_to_2", "2_to_4", "4_to_8", "over_8")
OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
AREA_FACTORS = (0.970, 0.985, 0.995, 1.0, 1.010)
STRESS = WIDTHS[2]
CONTOUR_WIDTHS = (2, 3, 4)
CONTOUR_BLENDS = (0.12, 0.25, 0.50, 0.85)
SINGLE_VIEWS = {"horizontal_flip": (0, True), "vertical_flip": (2, True), "rotate_180": (2, False)}
EDGE_STEPS = (24, 64, 112)
EDGE_AREAS = (0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.96, 0.98, 1.0)
PATCH_SIZE = 224


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_rows(actual, expected):
    for row, history in zip(actual, expected, strict=True):
        for metric in ("slice", "false_positive", "false_negative", "precision", "dice", "recall"):
            if abs(row[metric] - float(history[metric])) > 1e-12:
                raise ValueError(f"slice {row['slice']} did not reproduce {metric}")


def false_components(false_mask, distance):
    components, _ = label(false_mask, structure=np.ones((3, 3), dtype=bool))
    touching = np.unique(components[(distance <= 1) & false_mask])
    detached = false_mask & ~np.isin(components, touching)
    return detached


def overlay(image, current_only, reference_only, both):
    shade = np.uint8(np.rint(image[0] * 160.0))
    base = np.repeat(shade[:, :, None], 3, axis=2)
    for mask, color in ((current_only, (255, 117, 45)), (reference_only, (0, 214, 240)),
                        (both, (188, 130, 228))):
        base[mask] = color
    return Image.fromarray(base)


def save_montage(path, thumbnails, rows):
    cell, banner, caption, columns = 190, 50, 19, 5
    sheet = Image.new("RGB", (cell * columns, banner + (cell + caption) * 6), (18, 22, 29))
    draw = ImageDraw.Draw(sheet)
    regular = ImageFont.load_default(size=13)
    heading = ImageFont.load_default(size=17)
    draw.text((9, 5), "False positives on the same 30 ISBI slices", fill="white", font=heading)
    for x, caption_text, color in (
        (9, "Current only", (255, 117, 45)), (170, "Open U-Net only", (0, 214, 240)), (355, "Both", (188, 130, 228)),
    ):
        draw.text((x, 29), caption_text, fill=color, font=regular)
    for index, (thumbnail, row) in enumerate(zip(thumbnails, rows, strict=True)):
        y0, x0 = divmod(index, columns)
        x, y = x0 * cell, banner + y0 * (cell + caption)
        sheet.paste(thumbnail.resize((cell - 2, cell - 2), Image.Resampling.BOX), (x, y))
        draw.text((x + 4, y + cell), f"Slice {row['slice']:02} | net FP {row['net_fp']:+,}", fill="white", font=regular)
    sheet.save(path)


def diagnose(args):
    destination = args.output_dir / "matched_false_positives"
    destination.mkdir(exist_ok=True)
    images, targets = read_split(args.data_dir, "test")
    verify_reference(args.reference_dir, args.data_dir, images)
    profile, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    references = np.stack([probability >= 0.5 for probability in reference_probabilities(args.reference_dir)])
    started = perf_counter()
    probabilities = np.stack(tuple(predict(load_model(checkpoint), images)))
    current = np.stack([
        rank_mask(current_rankings(image, probability, boundary, context)[1], profile["area_fraction"])
        for image, probability in zip(images, probabilities, strict=True)
    ])
    historical = args.output_dir / "single_pass" / "finetune_precision_test_per_slice.csv"
    verify_rows(score(current, targets, 0.5), read_rows(historical))
    historical = read_rows(args.output_dir / "baseline_per_slice.csv")
    verify_rows(score(references, targets, 0.5), (row for row in historical if row["method"] == "open_keras_unet"))
    np.save(destination / "current_test_probabilities.npy", probabilities)
    np.save(destination / "current_test_masks.npy", current)
    np.save(destination / "open_unet_test_masks.npy", references)
    print(f"CHECK reproduced both masks on {len(current)} slices, including all stored FP and FN counts.", flush=True)

    rows, thumbnails = [], []
    for index, (image, target, own, other, probability) in enumerate(
        zip(images, targets, current, references, probabilities, strict=True), 1
    ):
        truth = target[0]
        false = own & ~truth
        other_false = other & ~truth
        own_only, other_only = false & ~other_false, other_false & ~false
        matching = false & other_false
        distance = distance_transform_edt(~truth)
        bins = np.digitize(distance, DISTANCE_BINS, right=True)
        detached = false_components(false, distance)
        other_detached = false_components(other_false, distance)
        darkness = gaussian_filter(image[0], 3.0) - image[0]
        own_count, other_count = int(false.sum()), int(other_false.sum())
        row = {
            "slice": index, "current_fp": own_count, "open_unet_fp": other_count,
            "net_fp": own_count - other_count,
            "current_only_fp": int(own_only.sum()), "open_unet_only_fp": int(other_only.sum()),
            "shared_fp": int(matching.sum()), "current_tp": int((own & truth).sum()),
            "open_unet_tp": int((other & truth).sum()),
            "current_only_far_prob_0_75": int((own_only & (distance > 4) & (probability >= 0.75)).sum()),
        }
        for name, exclusive, separate in (("current", own_only, detached), ("open_unet", other_only, other_detached)):
            counts = np.bincount(bins[exclusive], minlength=len(DISTANCE_NAMES))
            for distance_name, count in zip(DISTANCE_NAMES, counts, strict=True):
                row[f"{name}_only_{distance_name}"] = int(count)
            row[f"{name}_only_frame_8"] = int(exclusive.sum() - exclusive[8:-8, 8:-8].sum())
            row[f"{name}_only_far_detached"] = int((exclusive & (distance > 4) & separate).sum())
            row[f"{name}_only_far_darkness_sum"] = float(darkness[exclusive & (distance > 4)].sum(dtype=np.float64))
        rows.append(row)
        thumbnails.append(overlay(image, own_only, other_only, matching))

    with (destination / "false_positives_per_slice.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_montage(destination / "false_positives_30_slices.png", thumbnails, rows)
    totals = {column: sum(row[column] for row in rows) for column in rows[0] if column != "slice"}
    bands = {
        name: {
            "current_only": totals[f"current_only_{name}"],
            "open_unet_only": totals[f"open_unet_only_{name}"],
            "net": totals[f"current_only_{name}"] - totals[f"open_unet_only_{name}"],
        }
        for name in DISTANCE_NAMES
    }
    result = {
        "reference": "zhixuhao/unet at 7d08c6cf3293e0e772433c251aa3a70eb43166ce",
        "test_slices": len(rows), "reproduced_metric_rows": 2 * len(rows),
        "current_test_probabilities_sha256": sha256(destination / "current_test_probabilities.npy"),
        "current_test_masks_sha256": sha256(destination / "current_test_masks.npy"),
        "seconds": perf_counter() - started,
        "slices_more_fp": sum(row["net_fp"] > 0 for row in rows),
        "slices_fewer_fp": sum(row["net_fp"] < 0 for row in rows),
        "totals": totals, "distance_bins": bands,
        "largest_fp_excess": [row["slice"] for row in sorted(rows, key=lambda row: row["net_fp"], reverse=True)[:5]],
    }
    write_json(destination / "diagnosis.json", result)
    print(f"DIAG slices={len(rows)} more={result['slices_more_fp']} fewer={result['slices_fewer_fp']} "
          f"current_fp={totals['current_fp']} open_unet_fp={totals['open_unet_fp']} net={totals['net_fp']}", flush=True)
    for name, band in bands.items():
        print(f"DISTANCE {name} current_only={band['current_only']} open_unet_only={band['open_unet_only']} net={band['net']}", flush=True)


def previous_rankings(images, probabilities, boundary, context):
    return [
        current_rankings(image, probability, boundary, context)[1]
        for image, probability in zip(images, probabilities, strict=True)
    ]


def aligned_ranking(ranking, offset):
    priority, candidates, locked, area = ranking
    shifted = shift(priority.reshape(locked.shape), offset, order=1, mode="nearest", prefilter=False)
    return shifted.ravel(), candidates, locked, area


def chosen_profiles(candidates, baseline):
    selected = {}
    for name, guard in (("both_widths", "both_widths_change"), ("two_pixel_width", "two_pixel_width_change")):
        viable = [
            row for row in candidates if row[guard] >= -1e-12
            and row["validation"][STRESS]["precision"] > baseline[STRESS]["precision"]
        ]
        if viable:
            choice = max(viable, key=lambda row: row["validation"][STRESS]["precision"])
            if choice not in selected.values():
                selected[name] = choice
    return selected


def describe_candidate(candidate, widths, baseline):
    return {
        **candidate, "validation": widths,
        "both_widths_change": quality_delta(widths, baseline, WIDTHS[1:]),
        "two_pixel_width_change": quality_delta(widths, baseline, (STRESS,)),
    }


def select_alignment(args):
    destination = args.output_dir / "matched_false_positives"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    images = images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    probabilities = np.stack(tuple(predict(load_model(checkpoint), images)))
    np.save(destination / "current_validation_probabilities.npy", probabilities)
    rankings = previous_rankings(images, probabilities, boundary, context)
    baseline = previous["validation"]
    check = validation_metrics([rank_mask(ranking, previous["area_fraction"]) for ranking in rankings], widths)
    if abs(check[STRESS]["dice"] - baseline[STRESS]["dice"]) > 1e-12:
        raise ValueError("previous validation Dice did not reproduce")
    candidates = []
    for offset in product(OFFSETS, repeat=2):
        aligned = [aligned_ranking(ranking, offset) for ranking in rankings]
        for factor in AREA_FACTORS:
            area = previous["area_fraction"] * factor
            metrics = validation_metrics([rank_mask(ranking, area) for ranking in aligned], widths)
            candidates.append(describe_candidate({"offset_yx": offset, "area_fraction": area}, metrics, baseline))
    selected = chosen_profiles(candidates, baseline)
    write_json(destination / "alignment_validation.json", {
        "validation_slices": "26-30 of training TIFF", "profiles": selected, "candidates": candidates,
    })
    for name, row in selected.items():
        values = row["validation"][STRESS]
        print(f"SELECT alignment {name} offset_yx={row['offset_yx']} area={row['area_fraction']:.5f} "
              f"val_p={values['precision']:.6f} val_d={values['dice']:.6f} val_r={values['recall']:.6f}", flush=True)
    if not selected:
        print("VALIDATION alignment has no eligible precision gain", flush=True)


def test_inputs(args):
    destination = args.output_dir / "matched_false_positives"
    images, targets = read_split(args.data_dir, "test")
    cache = destination / "current_test_probabilities.npy"
    if sha256(cache) != read_json(destination / "diagnosis.json")["current_test_probabilities_sha256"]:
        raise ValueError("the one-forward test cache changed after the paired diagnosis")
    probabilities = np.load(cache, mmap_mode="r")
    _, _, context = load_previous(args)
    return images, targets, probabilities, context, load_boundary(args.output_dir)


def record_test(args, experiment, predictions, targets, seconds):
    destination = args.output_dir / "matched_false_positives"
    cases = {name: score(masks, targets, 0.5) for name, masks in predictions.items()}
    write_rows(destination / f"{experiment}_test_per_slice.csv", cases)
    result = {name: test_comparison(args, rows) for name, rows in cases.items()}
    write_json(destination / f"{experiment}_test.json", {
        "test_slices": len(targets), "model_forwards_per_slice": 1, "postprocess_seconds": seconds, "metrics": result,
    })
    for name, values in result.items():
        print(f"TEST {experiment} {name} P={values['precision']:.8f} D={values['dice']:.8f} "
              f"R={values['recall']:.8f} FP={values['false_positive']:.2f} target_met={values['target_met']}", flush=True)


def evaluate_alignment(args):
    destination = args.output_dir / "matched_false_positives"
    profiles = read_json(destination / "alignment_validation.json")["profiles"]
    if not profiles:
        return
    images, targets, probabilities, context, boundary = test_inputs(args)
    started = perf_counter()
    rankings = previous_rankings(images, probabilities, boundary, context)
    predictions = {
        name: [
            rank_mask(aligned_ranking(ranking, row["offset_yx"]), row["area_fraction"])
            for ranking in rankings
        ]
        for name, row in profiles.items()
    }
    record_test(args, "alignment", predictions, targets, perf_counter() - started)


def contour_field(image, probability, ranking, area_fraction):
    mask = rank_mask(ranking, area_fraction)
    signed = (distance_transform_edt(mask) - distance_transform_edt(~mask)).astype(np.float32)
    priority = ranking[0].reshape(mask.shape)
    priority = priority - priority[mask].min()
    level = gaussian_filter(probability, 1.4)
    dy, dx = np.gradient(level)
    strength = np.hypot(dy, dx)
    normal = np.stack((dy, dx)) / np.maximum(strength, 1e-3)
    mean = gaussian_filter(image, 6)
    second_moment = gaussian_filter(np.square(image), 6)
    deviation = np.sqrt(np.maximum(second_moment - np.square(mean), 0))
    gray = (gaussian_filter(image, 1.1) - mean) / (0.03 + deviation)
    xy = np.indices(image.shape, dtype=np.float32)
    offsets = (-4.0, -2.0, 2.0, 4.0)
    gray_samples = [
        map_coordinates(gray, xy + offset * normal, order=1, mode="reflect", prefilter=False)
        for offset in offsets
    ]
    near_level = [
        map_coordinates(level, xy + offset * normal, order=1, mode="reflect", prefilter=False)
        for offset in (-2.0, 2.0)
    ]
    features = [
        priority, signed, probability, level, strength, deviation, gray, *gray_samples, *near_level,
        gray - np.minimum(gray_samples[0], gray_samples[-1]),
        gray_samples[1] - gray_samples[2],
    ]
    return mask, signed, features


def fit_contours(images, labels, probabilities, boundary, context, offset, area_fraction):
    rng = np.random.default_rng(18649)
    matrix, annotations = [], []
    two_widths = label_widths(labels)[1:]
    for index, (image, probability) in enumerate(zip(images, probabilities, strict=True)):
        original = current_rankings(image, probability, boundary, context)[1]
        displacement = rng.choice((-0.9, 0.9), size=2)
        for jitter in (np.zeros(2), displacement):
            moved = np.asarray(offset) + jitter
            ranking = aligned_ranking(original, moved)
            shifted_probability = shift(probability, moved, order=1, mode="nearest", prefilter=False)
            _, signed, features = contour_field(image[0], shifted_probability, ranking, area_fraction)
            band = np.flatnonzero(np.abs(signed) <= 4)
            pixels = rng.choice(band, 4600, replace=False)
            matrix.append(np.column_stack([feature.ravel()[pixels] for feature in features]))
            annotations.append(np.column_stack([truth[index].ravel()[pixels] for truth in two_widths]))
    features = np.vstack(matrix).astype(np.float64)
    targets = np.vstack(annotations)
    means, scales = features.mean(axis=0), features.std(axis=0)
    features -= means
    features /= scales
    models = {}
    for name, target in (
        ("two_pixel_labels", targets[:, 1]),
        ("mixed_width_labels", 0.25 * targets[:, 0] + 0.75 * targets[:, 1]),
    ):
        def objective(params):
            coefficients, intercept = params[:-1], params[-1]
            logits = features @ coefficients + intercept
            residual = expit(logits) - target
            penalty = 0.001
            return np.mean(np.logaddexp(0, logits) - target * logits) + penalty * (coefficients @ coefficients) / 2, np.r_[
                features.T @ residual / len(features) + penalty * coefficients, residual.mean(),
            ]

        fit = minimize(objective, np.zeros(features.shape[1] + 1), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"contour score fit did not converge: {fit.message}")
        coefficients = fit.x[:-1] / scales
        models[name] = {
            "coefficients": coefficients.tolist(), "intercept": float(fit.x[-1] - means @ coefficients),
        }
        print(f"FIT contour model={name} slices={len(images)} pixels={len(features)} loss={fit.fun:.6f}", flush=True)
    return models


def contour_fields(images, probabilities, boundary, context, offset, area_fraction):
    for image, probability in zip(images, probabilities, strict=True):
        original = current_rankings(image, probability, boundary, context)[1]
        aligned = aligned_ranking(original, offset)
        moved = shift(probability, offset, order=1, mode="nearest", prefilter=False)
        yield contour_field(image[0], moved, aligned, area_fraction)


def contour_ranking(mask, signed, centered_priority, local_score, width, blend):
    eligible = np.flatnonzero(np.abs(signed) <= width)
    locked = mask & (signed > width)
    priority = centered_priority + blend * (local_score - 0.5)
    return priority.ravel(), eligible, locked, int(mask.sum())


def select_contour(args):
    destination = args.output_dir / "matched_false_positives"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    alignment_profiles = read_json(destination / "alignment_validation.json")["profiles"]
    alignment = alignment_profiles.get("both_widths", {"offset_yx": (0.0, 0.0), "area_fraction": previous["area_fraction"]})
    offset, area_fraction = alignment["offset_yx"], alignment["area_fraction"]
    images, labels = read_split(args.data_dir, "train")
    train_images = images[TRAIN_SLICES]
    train_probabilities = np.stack(tuple(predict(load_model(checkpoint), train_images)))
    np.save(destination / "current_train_probabilities.npy", train_probabilities)
    models = fit_contours(train_images, labels[TRAIN_SLICES], train_probabilities, boundary, context, offset, area_fraction)
    val_images, widths = images[VALIDATION_SLICES], label_widths(labels[VALIDATION_SLICES])
    val_probabilities = np.load(destination / "current_validation_probabilities.npy", mmap_mode="r")
    geom = [
        (mask, signed, features[0], {name: context_scores(features, model) for name, model in models.items()})
        for mask, signed, features in contour_fields(val_images, val_probabilities, boundary, context, offset, area_fraction)
    ]
    baseline = previous["validation"]
    candidates = []
    for name, width, blend in product(models, CONTOUR_WIDTHS, CONTOUR_BLENDS):
        rankings = [
            contour_ranking(mask, signed, priority, fields[name], width, blend)
            for mask, signed, priority, fields in geom
        ]
        for factor in AREA_FACTORS:
            metrics = validation_metrics([rank_mask(ranking, factor) for ranking in rankings], widths)
            settings = {"model": name, "width": width, "blend": blend, "area_factor": factor}
            candidates.append(describe_candidate(settings, metrics, baseline))
    profiles = chosen_profiles(candidates, baseline)
    write_json(destination / "contour_validation.json", {
        "fitting_slices": "1-24", "validation_slices": "26-30", "offset_yx": offset,
        "base_area_fraction": area_fraction, "profiles": profiles, "models": models, "candidates": candidates,
    })
    for name, row in profiles.items():
        values = row["validation"][STRESS]
        print(f"SELECT contour {name} model={row['model']} width={row['width']} blend={row['blend']} "
              f"area_factor={row['area_factor']} val_p={values['precision']:.6f} val_r={values['recall']:.6f}", flush=True)
    if not profiles:
        print("VALIDATION contour has no eligible precision gain", flush=True)


def evaluate_contour(args):
    destination = args.output_dir / "matched_false_positives"
    validation = read_json(destination / "contour_validation.json")
    profiles = validation["profiles"]
    if not profiles:
        return
    images, targets, probabilities, context, boundary = test_inputs(args)
    started = perf_counter()
    predictions = {name: [] for name in profiles}
    used_models = {row["model"] for row in profiles.values()}
    for mask, signed, features in contour_fields(
        images, probabilities, boundary, context, validation["offset_yx"], validation["base_area_fraction"]
    ):
        fields = {name: context_scores(features, validation["models"][name]) for name in used_models}
        for name, row in profiles.items():
            ranking = contour_ranking(mask, signed, features[0], fields[row["model"]], row["width"], row["blend"])
            predictions[name].append(rank_mask(ranking, row["area_factor"]))
    record_test(args, "contour", predictions, targets, perf_counter() - started)


def view_probabilities(model, images, view):
    turns, flip = SINGLE_VIEWS[view]
    transformed = (orient(image, turns, flip) for image in images)
    for probability in predict(model, transformed):
        yield unorient(probability, turns, flip)


def select_view(args):
    destination = args.output_dir / "matched_false_positives"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    images, widths = images[VALIDATION_SLICES], label_widths(labels[VALIDATION_SLICES])
    baseline = previous["validation"]
    model = load_model(checkpoint)
    candidates = []
    for view in SINGLE_VIEWS:
        rankings = previous_rankings(images, view_probabilities(model, images, view), boundary, context)
        for offset in product((-0.5, 0.0, 0.5), repeat=2):
            aligned = [aligned_ranking(ranking, offset) for ranking in rankings]
            for factor in AREA_FACTORS:
                amount = previous["area_fraction"] * factor
                masks = [rank_mask(ranking, amount) for ranking in aligned]
                settings = {"view": view, "offset_yx": offset, "area_fraction": amount}
                candidates.append(describe_candidate(settings, validation_metrics(masks, widths), baseline))
    profiles = chosen_profiles(candidates, baseline)
    write_json(destination / "view_validation.json", {
        "validation_slices": "26-30", "profiles": profiles, "candidates": candidates,
    })
    for name, row in profiles.items():
        metrics = row["validation"][STRESS]
        print(f"SELECT view {name} view={row['view']} offset={row['offset_yx']} "
              f"area={row['area_fraction']:.5f} val_p={metrics['precision']:.6f} val_r={metrics['recall']:.6f}", flush=True)
    if not profiles:
        print("VALIDATION single transformed input has no eligible precision gain", flush=True)


def evaluate_view(args):
    destination = args.output_dir / "matched_false_positives"
    profiles = read_json(destination / "view_validation.json")["profiles"]
    if not profiles:
        return
    _, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    model = load_model(checkpoint)
    started = perf_counter()
    predictions = {}
    for view in dict.fromkeys(row["view"] for row in profiles.values()):
        rankings = previous_rankings(images, view_probabilities(model, images, view), boundary, context)
        for name, row in profiles.items():
            if row["view"] == view:
                predictions[name] = [
                    rank_mask(aligned_ranking(ranking, row["offset_yx"]), row["area_fraction"])
                    for ranking in rankings
                ]
    record_test(args, "view", predictions, targets, perf_counter() - started)


def evaluate_direction_check(args):
    destination = args.output_dir / "matched_false_positives"
    validated = read_json(destination / "alignment_validation.json")
    anchor = validated["profiles"]["both_widths"]
    # This one-pixel horizontal change is a retrospective check of the observed test error direction.
    offset = [anchor["offset_yx"][0], -1.0]
    amount = anchor["area_fraction"]
    validation_row = next(row for row in validated["candidates"]
                          if row["offset_yx"] == offset and row["area_fraction"] == amount)
    write_json(destination / "direction_check_settings.json", {
        "source": "leftward displacement hypothesized from the matched test error diagnosis",
        "use": "retrospective check on the diagnosed cohort",
        "offset_yx": offset, "area_fraction": amount, "validation": validation_row["validation"],
    })
    images, targets, probabilities, context, boundary = test_inputs(args)
    started = perf_counter()
    masks = [
        rank_mask(aligned_ranking(ranking, offset), amount)
        for ranking in previous_rankings(images, probabilities, boundary, context)
    ]
    record_test(args, "direction_check", {"retrospective_left_pixel": masks}, targets, perf_counter() - started)


class BoundaryLoss(nn.Cell):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def construct(self, logits, labels):
        logits = logits[:, :, 24:-24, 24:-24]
        desired = labels[:, 0:1, 24:-24, 24:-24]
        edge_weight = labels[:, 1:2, 24:-24, 24:-24]
        original = labels[:, 2:3, 24:-24, 24:-24]
        near = ops.sum(edge_weight * self.bce(logits, desired)) / (ops.sum(edge_weight) + 1e-6)
        protection = ops.mean((1 - edge_weight) * self.bce(logits, original))
        return near + 1.1 * protection


def edge_patches(images, labels, teacher):
    outside = np.stack([distance_transform_edt(~row[0]) for row in labels]).astype(np.float32)
    inside = np.stack([distance_transform_edt(row[0]) for row in labels]).astype(np.float32)
    desired = np.interp(outside, (0, 1, 2, 3, 4), (1, 0.84, 0.53, 0.10, 0)).astype(np.float32)
    # Anchor the existing predictor away from a narrow strip around the intended width.
    edge_weight = np.exp(-np.square((outside - inside - 1.8) / 1.9))
    fields = np.concatenate([images, desired[:, None], edge_weight[:, None], teacher[:, None]], axis=1)
    rng = np.random.default_rng(50911)
    for _ in range(max(EDGE_STEPS)):
        index = int(rng.integers(len(images)))
        y, x = rng.integers(0, images.shape[-1] - PATCH_SIZE + 1, size=2)
        patch = fields[index, :, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
        patch = orient(patch, int(rng.integers(4)), bool(rng.integers(2)))
        yield Tensor(np.ascontiguousarray(patch[None, :1])), Tensor(np.ascontiguousarray(patch[None, 1:]))


def select_edge_model(args):
    destination = args.output_dir / "matched_false_positives"
    previous, checkpoint, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    alignment = read_json(destination / "alignment_validation.json")["profiles"]["both_widths"]["offset_yx"]
    images, labels = read_split(args.data_dir, "train")
    train_images, validation_images = images[TRAIN_SLICES], images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    teacher = np.load(destination / "current_train_probabilities.npy", mmap_mode="r")
    ms.set_seed(50911)
    model = load_model(checkpoint)
    tuning = ("decoder1.", "head.")
    for name, parameter in model.parameters_and_names():
        parameter.requires_grad = parameter.requires_grad and name.startswith(tuning)
    for _, layer in model.cells_and_names():
        if isinstance(layer, nn.BatchNorm2d):
            layer.use_batch_statistics = False
    optimizer = nn.Adam(model.trainable_params(), learning_rate=0.00005)
    train_step = nn.TrainOneStepCell(nn.WithLossCell(model, BoundaryLoss()), optimizer)
    train_step.set_train(True)
    candidates, checkpoints, losses = [], {}, []
    started = perf_counter()
    for step, (image, target) in enumerate(edge_patches(train_images, labels[TRAIN_SLICES], teacher), 1):
        loss = float(train_step(image, target).asnumpy())
        if not np.isfinite(loss):
            raise RuntimeError(f"non-finite boundary loss at step {step}")
        losses.append(loss)
        if step not in EDGE_STEPS:
            continue
        model.set_train(False)
        rankings = previous_rankings(validation_images, predict(model, validation_images), boundary, context)
        shifted = [aligned_ranking(ranking, alignment) for ranking in rankings]
        stage = []
        for area in EDGE_AREAS:
            metrics = validation_metrics([rank_mask(ranking, area) for ranking in shifted], widths)
            settings = {"step": step, "offset_yx": alignment, "area_fraction": area}
            stage.append(describe_candidate(settings, metrics, previous["validation"]))
        candidates.extend(stage)
        path = destination / f"boundary_decoder_{step:03}.ckpt"
        ms.save_checkpoint(model, str(path))
        checkpoints[step] = path
        print(f"TRAIN decoder step={step} loss={np.mean(losses[-24:]):.6f} "
              f"guarded_profiles={len(chosen_profiles(stage, previous['validation']))} "
              f"seconds={perf_counter() - started:.2f}", flush=True)
        train_step.set_train(True)
    profiles = chosen_profiles(candidates, previous["validation"])
    for name, row in profiles.items():
        path = checkpoints[row["step"]]
        row["checkpoint"] = path.name
        row["sha256"] = sha256(path)
        print(f"SELECT decoder {name} step={row['step']} area={row['area_fraction']:.3f} "
              f"val_p={row['validation'][STRESS]['precision']:.6f}", flush=True)
    write_json(destination / "decoder_validation.json", {
        "fit_slices": "1-24", "validation_slices": "26-30", "profiles": profiles,
        "candidates": candidates, "losses": losses,
    })
    if not profiles:
        print("VALIDATION boundary decoder has no eligible precision gain", flush=True)


def evaluate_edge_model(args):
    destination = args.output_dir / "matched_false_positives"
    profiles = read_json(destination / "decoder_validation.json")["profiles"]
    if not profiles:
        return
    _, _, context = load_previous(args)
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    started = perf_counter()
    predictions = {}
    for filename in dict.fromkeys(row["checkpoint"] for row in profiles.values()):
        checkpoint = destination / filename
        group = {name: row for name, row in profiles.items() if row["checkpoint"] == filename}
        if any(sha256(checkpoint) != row["sha256"] for row in group.values()):
            raise ValueError("boundary decoder checkpoint changed after selection")
        rankings = previous_rankings(images, predict(load_model(checkpoint), images), boundary, context)
        for name, row in group.items():
            predictions[name] = [
                rank_mask(aligned_ranking(ranking, row["offset_yx"]), row["area_fraction"])
                for ranking in rankings
            ]
    record_test(args, "decoder", predictions, targets, perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("diagnose")
    command.add_argument("--reference-dir", type=Path, required=True)
    command.set_defaults(run=diagnose)
    commands.add_parser("select-alignment").set_defaults(run=select_alignment)
    commands.add_parser("evaluate-alignment").set_defaults(run=evaluate_alignment)
    commands.add_parser("select-contour").set_defaults(run=select_contour)
    commands.add_parser("evaluate-contour").set_defaults(run=evaluate_contour)
    commands.add_parser("select-view").set_defaults(run=select_view)
    commands.add_parser("evaluate-view").set_defaults(run=evaluate_view)
    commands.add_parser("evaluate-direction-check").set_defaults(run=evaluate_direction_check)
    commands.add_parser("select-decoder").set_defaults(run=select_edge_model)
    commands.add_parser("evaluate-decoder").set_defaults(run=evaluate_edge_model)
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
