"""Fine-tune one U-Net with extra weight on distant, high-confidence false positives."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from scipy.ndimage import distance_transform_edt

from compare_isbi import load_model, predict, score, sha256, summarize, verify_protocol, write_rows
from refine_isbi_precision import load_boundary, rank_maps, rank_mask
from refine_isbi_single_pass import QUALITY, WIDTHS, context_scores, contextual_features, label_widths, mix_ranking
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


PATCH_SIZE = 192
LOSS_MARGIN = 16
STAGES = (32, 64)
AREA_FRACTIONS = (0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 0.995, 1.0, 1.01, 1.02, 1.04, 1.06, 1.08)


class DistantNegativeLoss(nn.Cell):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def construct(self, logits, labels):
        core = slice(LOSS_MARGIN, -LOSS_MARGIN)
        logits = logits[:, :, core, core]
        targets = labels[:, :1, core, core]
        far = labels[:, 1:, core, core]
        probabilities = ops.sigmoid(logits)
        hard_negative_weight = 1 + 2.5 * far * ops.square(ops.stop_gradient(probabilities))
        cross_entropy = ops.mean(self.bce(logits, targets) * hard_negative_weight)
        dice = (2 * ops.sum(probabilities * targets)) / ops.sum(probabilities + targets)
        return cross_entropy + 0.25 * (1 - dice)


def training_fields(images, labels):
    native, wider, widest = label_widths(labels)
    soft = 0.40 * native + 0.30 * wider + 0.30 * widest
    far = np.stack([distance_transform_edt(~label[0])[None] > 4 for label in native])
    return np.concatenate([images, soft.astype(np.float32), far.astype(np.float32)], axis=1)


def patches(fields, rng):
    for _ in range(max(STAGES)):
        index = int(rng.integers(len(fields)))
        top, left = rng.integers(0, fields.shape[-1] - PATCH_SIZE + 1, size=2)
        patch = fields[index, :, top:top + PATCH_SIZE, left:left + PATCH_SIZE]
        patch = np.rot90(patch, int(rng.integers(4)), axes=(-2, -1))
        if rng.integers(2):
            patch = patch[..., ::-1]
        image = np.ascontiguousarray(patch[None, :1])
        contrast, shift = rng.uniform(0.92, 1.08), rng.uniform(-0.025, 0.025)
        image = np.clip((image - 0.5) * contrast + 0.5 + shift, 0, 1)
        yield Tensor(image), Tensor(np.ascontiguousarray(patch[None, 1:]))


def profiles_for_stage(images, probabilities, label_variants, baselines, boundary, context_model, step):
    rankings = list(rank_maps(probabilities, probabilities, boundary, "whole", 0.04))
    context = [
        context_scores(contextual_features(image[0], probability), context_model)
        for image, probability in zip(images, probabilities, strict=True)
    ]
    adjusted = [mix_ranking(ranking, priority, 0.65) for ranking, priority in zip(rankings, context, strict=True)]
    for use_context, field in ((False, rankings), (True, adjusted)):
        for fraction in AREA_FRACTIONS:
            masks = [rank_mask(ranking, fraction) for ranking in field]
            results = [summarize(score(masks, labels, 0.5)) for labels in label_variants]
            worst = min(
                metrics[key] - baselines[width][key]
                for width, metrics in zip(WIDTHS, results, strict=True) for key in QUALITY
            )
            yield {
                "step": step, "context": use_context, "area_fraction": fraction,
                "retains_validation_quality": worst >= -1e-12, "worst_quality_change": worst,
                "mean_precision": float(np.mean([metrics["precision"] for metrics in results])),
                "validation": dict(zip(WIDTHS, results, strict=True)),
            }


def choose_profile(candidates):
    def order(row):
        passes = row["retains_validation_quality"]
        return passes, row["mean_precision"] if passes else row["worst_quality_change"]

    return max(candidates, key=order)


def resolve_context(destination):
    profile = json.loads((destination / "context_validation.json").read_text(encoding="utf-8"))
    models = json.loads((destination / "context_models.json").read_text(encoding="utf-8"))
    return profile["baselines"], models[profile["profiles"]["context_choice"]["model"]]


def fit(args):
    destination = args.output_dir / "single_pass"
    baselines, context_model = resolve_context(destination)
    boundary = load_boundary(args.output_dir)
    images, labels = read_split(args.data_dir, "train")
    validation_images = images[VALIDATION_SLICES]
    validation_labels = label_widths(labels[VALIDATION_SLICES])
    fields = training_fields(images[TRAIN_SLICES], labels[TRAIN_SLICES])
    ms.set_seed(2026)
    model = load_model(args.checkpoint)
    for _, layer in model.cells_and_names():
        if isinstance(layer, nn.BatchNorm2d):
            layer.use_batch_statistics = False
    optimizer = nn.Adam(model.trainable_params(), learning_rate=0.00006)
    train_step = nn.TrainOneStepCell(nn.WithLossCell(model, DistantNegativeLoss()), optimizer)
    train_step.set_train(True)
    candidates = []
    checkpoints = {}
    losses = []
    started = perf_counter()
    print(f"FIT distant negatives slices={len(fields)} patch={PATCH_SIZE} lr=0.00006 steps={max(STAGES)}", flush=True)
    for step, (image, target) in enumerate(patches(fields, np.random.default_rng(2026)), 1):
        value = float(train_step(image, target).asnumpy())
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite loss at step {step}")
        losses.append(value)
        if step not in STAGES:
            continue
        model.set_train(False)
        probabilities = np.stack(tuple(predict(model, validation_images)))
        stage = list(profiles_for_stage(validation_images, probabilities, validation_labels, baselines, boundary, context_model, step))
        candidates.extend(stage)
        checkpoint = destination / f"distant_negatives_step_{step:03}.ckpt"
        ms.save_checkpoint(model, str(checkpoint))
        checkpoints[step] = checkpoint
        choice = choose_profile(stage)
        print(
            f"VALIDATION step={step} loss={np.mean(losses[-32:]):.6f} "
            f"mean_precision={choice['mean_precision']:.6f} "
            f"worst_quality_change={choice['worst_quality_change']:+.6f} "
            f"seconds={perf_counter() - started:.2f}",
            flush=True,
        )
        train_step.set_train(True)
    chosen = choose_profile(candidates)
    checkpoint = checkpoints[chosen["step"]]
    chosen = {**chosen, "checkpoint": checkpoint.name, "sha256": sha256(checkpoint)}
    write_json(destination / "finetune_validation.json", {
        "training_slices": "1-24", "validation_slices": "26-30",
        "selected_profile": chosen, "candidates": candidates, "losses": losses,
    })
    print(f"SELECTED step={chosen['step']} context={chosen['context']} area={chosen['area_fraction']:.3f}", flush=True)


def select_precision(args):
    destination = args.output_dir / "single_pass"
    experiment = json.loads((destination / "finetune_validation.json").read_text(encoding="utf-8"))
    context = json.loads((destination / "context_validation.json").read_text(encoding="utf-8"))
    width = "two_pixels_wider"
    reference = context["profiles"]["context_choice"]["validation"][width]
    viable = [
        row for row in experiment["candidates"]
        if all(row["validation"][width][key] >= reference[key] for key in QUALITY)
    ]
    chosen = max(viable, key=lambda row: row["validation"][width]["precision"])
    checkpoint = destination / f"distant_negatives_step_{chosen['step']:03}.ckpt"
    chosen = {**chosen, "checkpoint": checkpoint.name, "sha256": sha256(checkpoint)}
    write_json(destination / "finetune_precision_validation.json", {
        "selection": "maximize precision on the two-pixel wider validation labels while retaining the first one-pass method's Dice and recall there",
        "validation_slices": "26-30 of the train TIFF",
        "reference": reference,
        "selected_profile": chosen,
    })
    print(
        f"SELECTED precision profile step={chosen['step']} context={chosen['context']} "
        f"area={chosen['area_fraction']:.3f} validation_precision={chosen['validation'][width]['precision']:.6f} "
        f"validation_dice={chosen['validation'][width]['dice']:.6f} "
        f"validation_recall={chosen['validation'][width]['recall']:.6f}",
        flush=True,
    )


def evaluate(args):
    destination = args.output_dir / "single_pass"
    stored = json.loads((args.output_dir / "precision_refinement" / "test_summary.json").read_text(encoding="utf-8"))
    profile = json.loads((destination / f"{args.run_name}_validation.json").read_text(encoding="utf-8"))["selected_profile"]
    checkpoint = destination / profile["checkpoint"]
    if sha256(checkpoint) != profile["sha256"]:
        raise ValueError("fine-tuned checkpoint differs from the validation selection")
    boundary = load_boundary(args.output_dir)
    images, targets = read_split(args.data_dir, "test")
    _, context_model = resolve_context(destination)
    model = load_model(checkpoint)
    started = perf_counter()
    masks = []
    for image, probability in zip(images, predict(model, images), strict=True):
        ranking = next(rank_maps([probability], [probability], boundary, "whole", 0.04))
        if profile["context"]:
            context = context_scores(contextual_features(image[0], probability), context_model)
            ranking = mix_ranking(ranking, context, 0.65)
        masks.append(rank_mask(ranking, profile["area_fraction"]))
    rows = score(masks, targets, 0.5)
    if len(rows) != stored["test_slices"]:
        raise ValueError("test volume has a different slice count")
    write_rows(destination / f"{args.run_name}_test_per_slice.csv", {args.run_name: rows})
    metrics = summarize(rows)
    baseline = stored["metrics"]["validation_choice"]
    metrics["comparison"] = {key: metrics[key] - baseline[key] for key in (*QUALITY, "precision", "false_positive")}
    metrics["target_met"] = (
        metrics["precision"] > 0.90 and metrics["dice"] >= baseline["dice"]
        and metrics["recall"] >= baseline["recall"]
    )
    result = {
        "test_slices": len(rows), "model_forwards_per_slice": 1,
        "inference_seconds": perf_counter() - started, "metrics": metrics,
    }
    write_json(destination / f"{args.run_name}_test.json", result)
    print(f"TEST {args.run_name} {json.dumps(result)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("fit").set_defaults(run=fit)
    commands.add_parser("evaluate").set_defaults(run=evaluate, run_name="finetune")
    commands.add_parser("select-precision").set_defaults(run=select_precision)
    commands.add_parser("evaluate-precision").set_defaults(run=evaluate, run_name="finetune_precision")
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
