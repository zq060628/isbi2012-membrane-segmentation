"""Score published ISBI predictions and calibrate our checkpoint on validation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.special import expit

from train import (
    SCORES,
    VALIDATION_SLICES,
    measure_mask,
    read_split,
    read_volume,
    recover_boundary,
    write_json,
)
from vision_model import UNet


REFERENCE = "zhixuhao/unet@7d08c6cf3293e0e772433c251aa3a70eb43166ce"
BASELINE_THRESHOLD = 0.50
THRESHOLDS = tuple(value / 1000 for value in range(100, 701, 25))
FLIP_MIN_GAIN = 0.005
BOUNDARY_CANDIDATES = ((0, 0.50), *((r, p) for r in (1, 2) for p in (0.20, 0.30, 0.40)))
MAX_ORIGINAL_VALIDATION_LOSS = 0.01
METRICS = (*SCORES, "interior_dice", "predicted_membrane_fraction", "false_negative", "false_positive")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(probabilities, labels, threshold):
    rows = []
    for index, (probability, label) in enumerate(zip(probabilities, labels, strict=True), 1):
        target = label[0]
        predicted = probability >= threshold
        if predicted.shape != target.shape:
            raise ValueError(f"slice {index}: prediction and label shapes differ")
        rows.append({
            "slice": index,
            **measure_mask(predicted, target),
            "interior_dice": measure_mask(~predicted, ~target)["dice"],
            "predicted_membrane_fraction": float(predicted.mean()),
            "false_negative": int(np.count_nonzero(~predicted & target)),
            "false_positive": int(np.count_nonzero(predicted & ~target)),
        })
    return rows


def summarize(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}


def write_rows(file, cases):
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("method", "slice", *METRICS))
        writer.writeheader()
        for method, rows in cases.items():
            writer.writerows({"method": method, **row} for row in rows)


def verify_reference(root, data_dir, test):
    """Check the source images and ground truth convention before scoring predictions."""
    original_labels = read_volume(data_dir / "train-labels.tif")
    for index, (image, label) in enumerate(zip(test, original_labels, strict=True)):
        with Image.open(root / "test" / f"{index}.png") as source:
            reference_input = np.asarray(source.convert("L"), dtype=np.float32) / 255.0
        if not np.array_equal(reference_input, image[0]):
            raise ValueError(f"reference test image {index} differs from the ISBI test volume")
        with Image.open(root / "train" / "label" / f"{index}.png") as source:
            reference_label = np.asarray(source.convert("L"))
        if not np.array_equal(reference_label, label):
            raise ValueError(f"reference training label {index} has a different annotation convention")


def reference_probabilities(root):
    for index in range(30):
        with Image.open(root / "test" / f"{index}_predict.png") as source:
            intensity = np.asarray(source)
        if intensity.shape != (256, 256) or intensity.dtype != np.uint16:
            raise ValueError(f"reference prediction {index} must be a 256x256 16-bit PNG")
        # The author's code predicts white (cell interior) probability.
        membrane = 1.0 - intensity.astype(np.float32) / 65535.0
        upscaled = Image.fromarray(membrane).resize((512, 512), Image.Resampling.BILINEAR)
        yield np.asarray(upscaled)


def load_model(checkpoint):
    ms.set_device("CPU")
    ms.set_context(mode=ms.GRAPH_MODE)
    model = UNet()
    missing, unused = ms.load_param_into_net(
        model, ms.load_checkpoint(str(checkpoint)), strict_load=True
    )
    if missing or unused:
        raise ValueError(f"checkpoint mismatch: missing={missing}, unused={unused}")
    model.set_train(False)
    return model


def predict(model, images):
    for image in images:
        logits = model(Tensor(np.ascontiguousarray(image[None]))).asnumpy()[0, 0]
        yield expit(logits)


def mirrored(model, images, original):
    flipped_inputs = (image[..., ::-1] for image in images)
    flipped_outputs = predict(model, flipped_inputs)
    for first, flipped in zip(original, flipped_outputs, strict=True):
        yield (first + flipped[:, ::-1]) * 0.5


def signature(args):
    return {
        "checkpoint_sha256": sha256(args.checkpoint),
        "test_volume_sha256": sha256(args.data_dir / "test-volume.tif"),
        "test_labels_sha256": sha256(args.data_dir / "test-labels.tif"),
        "train_volume_sha256": sha256(args.data_dir / "train-volume.tif"),
        "train_labels_sha256": sha256(args.data_dir / "train-labels.tif"),
    }


def baseline(args):
    args.output_dir.mkdir(parents=True)
    protocol = {
        **signature(args),
        "reference": REFERENCE,
        "reference_prediction": "published 16-bit PNG, interior to membrane, bilinear 256 to 512",
        "test": "separate official test TIFF, all 30 slices in order",
        "foreground": "black pixel (0) in the original TIFF label",
        "scoring": "Dice, precision and recall computed per slice, then macro averaged",
        "threshold": BASELINE_THRESHOLD,
        "validation": "train TIFF slices 26-30, one-based",
        "calibration_thresholds": THRESHOLDS,
        "flip_min_validation_gain": FLIP_MIN_GAIN,
    }
    write_json(args.output_dir / "protocol.json", protocol)
    test, targets = read_split(args.data_dir, "test")
    verify_reference(args.reference_dir, args.data_dir, test)
    print("Input verification: 30/30 identical test images and 30/30 identical training labels.", flush=True)
    reference_rows = score(reference_probabilities(args.reference_dir), targets, BASELINE_THRESHOLD)
    print(f"Reference: {json.dumps(summarize(reference_rows))}", flush=True)

    started = perf_counter()
    local = np.stack(tuple(predict(load_model(args.checkpoint), test)))
    np.save(args.output_dir / "local_test_probabilities.npy", local)
    local_rows = score(local, targets, BASELINE_THRESHOLD)
    cases = {"open_keras_unet": reference_rows, "modelarts_bce_dice": local_rows}
    write_rows(args.output_dir / "baseline_per_slice.csv", cases)
    summary = {
        "test_slices": len(local_rows),
        "annotation_membrane_fraction": float(targets.mean()),
        "mindspore": ms.__version__,
        "inference_device": "CPU",
        "local_inference_seconds": perf_counter() - started,
        **{method: summarize(rows) for method, rows in cases.items()},
    }
    write_json(args.output_dir / "baseline.json", summary)
    print(f"BASELINE COMPLETE {json.dumps(summary)}", flush=True)


def choose_threshold(probabilities, labels):
    curve = [
        (threshold, summarize(score(probabilities, labels, threshold))["dice"])
        for threshold in THRESHOLDS
    ]
    best = max(curve, key=lambda item: (item[1], -abs(item[0] - BASELINE_THRESHOLD)))
    return best, curve


def verify_protocol(args):
    protocol = json.loads((args.output_dir / "protocol.json").read_text(encoding="utf-8"))
    if any(protocol[key] != digest for key, digest in signature(args).items()):
        raise ValueError("data or checkpoint changed since the baseline evaluation")


def improve(args):
    verify_protocol(args)
    train, train_targets = read_split(args.data_dir, "train")
    images, labels = train[VALIDATION_SLICES], train_targets[VALIDATION_SLICES]
    model = load_model(args.checkpoint)
    original = np.stack(tuple(predict(model, images)))
    flip_average = np.stack(tuple(mirrored(model, images, original)))
    (threshold, validation_dice), normal_curve = choose_threshold(original, labels)
    (flip_threshold, flip_dice), flip_curve = choose_threshold(flip_average, labels)
    use_flip = flip_dice - validation_dice >= FLIP_MIN_GAIN
    selection = {
        "selection_split": "train TIFF slices 26-30",
        "validation_dice_at_0_50": summarize(score(original, labels, BASELINE_THRESHOLD))["dice"],
        "single_pass": {"threshold": threshold, "validation_dice": validation_dice, "curve": normal_curve},
        "horizontal_flip_average": {"threshold": flip_threshold, "validation_dice": flip_dice, "curve": flip_curve},
        "selected": "horizontal_flip_average" if use_flip else "single_pass",
    }
    write_json(args.output_dir / "validation_selection.json", selection)
    print(
        f"VALIDATION SELECTED {selection['selected']} "
        f"single_threshold={threshold:.3f} single_dice={validation_dice:.6f} "
        f"flip_threshold={flip_threshold:.3f} flip_dice={flip_dice:.6f}",
        flush=True,
    )

    test, targets = read_split(args.data_dir, "test")
    local = np.load(args.output_dir / "local_test_probabilities.npy", mmap_mode="r")
    cases = {"single_pass_calibrated": score(local, targets, threshold)}
    used_threshold = threshold
    if use_flip:
        used_threshold = flip_threshold
        cases["horizontal_flip_calibrated"] = score(mirrored(model, test, local), targets, flip_threshold)
    write_rows(args.output_dir / "improved_per_slice.csv", cases)
    summary = {
        "test_slices": len(targets),
        "selected": selection["selected"],
        "selected_threshold": used_threshold,
        **{method: summarize(rows) for method, rows in cases.items()},
    }
    write_json(args.output_dir / "improvement.json", summary)
    print(f"IMPROVEMENT COMPLETE {json.dumps(summary)}", flush=True)


def boundary(args):
    verify_protocol(args)
    write_json(args.output_dir / "boundary_protocol.json", {
        "hypothesis": "weak pixels near detected membranes can recover thick boundary annotations",
        "seed_probability": BASELINE_THRESHOLD,
        "candidate_radius_and_weak_probability": BOUNDARY_CANDIDATES,
        "selection": "mean of original and one-pixel-expanded validation Dice",
        "maximum_original_validation_dice_loss": MAX_ORIGINAL_VALIDATION_LOSS,
        "split": "train TIFF slices 26-30, one-based",
        "test": "use only the selected method on the 30 test slices cached by baseline",
    })
    train, train_targets = read_split(args.data_dir, "train")
    images, labels = train[VALIDATION_SLICES], train_targets[VALIDATION_SLICES]
    probabilities = np.stack(tuple(predict(load_model(args.checkpoint), images)))
    np.save(args.output_dir / "validation_probabilities.npy", probabilities)
    thicker = np.stack([binary_dilation(label[0])[None] for label in labels])

    candidates = []
    for radius, weak in BOUNDARY_CANDIDATES:
        masks = [recover_boundary(probability, radius, weak) for probability in probabilities]
        original_dice = summarize(score(masks, labels, BASELINE_THRESHOLD))["dice"]
        thicker_dice = summarize(score(masks, thicker, BASELINE_THRESHOLD))["dice"]
        candidates.append({
            "radius": radius,
            "weak_probability": weak,
            "validation_dice": original_dice,
            "thicker_validation_dice": thicker_dice,
            "mean_validation_dice": (original_dice + thicker_dice) / 2,
        })
    minimum_dice = candidates[0]["validation_dice"] - MAX_ORIGINAL_VALIDATION_LOSS
    eligible = [row for row in candidates if row["validation_dice"] >= minimum_dice]
    selected = max(eligible, key=lambda row: (row["mean_validation_dice"], -row["radius"]))
    write_json(args.output_dir / "boundary_validation.json", {
        "selected": selected,
        "original_validation_dice_minimum": minimum_dice,
        "candidates": candidates,
    })
    print(f"BOUNDARY SELECTED {json.dumps(selected)}", flush=True)

    _, targets = read_split(args.data_dir, "test")
    maps = np.load(args.output_dir / "local_test_probabilities.npy", mmap_mode="r")
    masks = (
        recover_boundary(probability, selected["radius"], selected["weak_probability"])
        for probability in maps
    )
    rows = score(masks, targets, BASELINE_THRESHOLD)
    write_rows(args.output_dir / "boundary_per_slice.csv", {"boundary_recovery": rows})
    summary = {
        "test_slices": len(targets),
        "selected_on_validation": selected,
        "boundary_recovery": summarize(rows),
    }
    write_json(args.output_dir / "boundary.json", summary)
    print(f"BOUNDARY COMPLETE {json.dumps(summary)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    control = modes.add_parser("baseline")
    control.add_argument("--reference-dir", type=Path, required=True)
    control.set_defaults(run=baseline)
    modes.add_parser("improve").set_defaults(run=improve)
    modes.add_parser("boundary").set_defaults(run=boundary)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
