"""Compare a learned boundary correction with the frozen ISBI single-pass baseline."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from compare_isbi import score, sha256, summarize, write_rows
from refine_isbi_high_precision import load_previous, read_json
from refine_isbi_precision import load_boundary, rank_mask
from refine_isbi_single_pass import WIDTHS, label_widths
from target_isbi_false_positives import aligned_ranking, previous_rankings
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json
from vision_model import MembraneLoss, UNet


ARMS = {
    "region": {"residual": 0.0, "residual_pairs": 0.30},
    "swap": {"local_edges": 0.0, "local_swaps": 1.0},
}
PATCH = 128
QUALITY = ("dice", "recall")


class ResidualHead(nn.Cell):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(16, 8, 3, pad_mode="same", has_bias=True)
        self.offset = nn.Conv2d(8, 1, 1, weight_init="zeros")

    def construct(self, features):
        return 0.15 * ops.tanh(self.offset(ops.relu(self.local(features))))


class FeatureOutput(nn.Cell):
    def __init__(self, membrane):
        super().__init__()
        self.membrane = membrane

    def construct(self, features):
        return self.membrane(features), features


class CorrectionOutput(nn.Cell):
    def __init__(self, membrane, correction):
        super().__init__()
        self.membrane = membrane
        self.correction = correction

    def construct(self, features):
        return self.membrane(features), self.correction(features)


class FitLoss(nn.Cell):
    def __init__(self, head, pair_weight, local):
        super().__init__()
        self.head = head
        self.region = MembraneLoss(add_dice=True)
        self.pair_weight = pair_weight
        self.local = local

    def construct(self, features, priority, truth, nearest, weight):
        correction = self.head(features)
        corrected = priority + correction
        if self.local:
            flat = ops.reshape(corrected, (-1,))
            positive = ops.gather(flat, nearest, 0)
            penalty = ops.softplus(10.0 * flat) + ops.softplus(-10.0 * positive)
            if self.pair_weight:
                penalty += self.pair_weight * ops.softplus(10.0 * (flat - positive + 0.025))
            loss = ops.sum(weight * penalty) / (ops.sum(weight) + 1e-6)
        else:
            loss = self.region(10.0 * corrected[:, :, 2:-2, 2:-2], truth[:, :, 2:-2, 2:-2])
            if self.pair_weight:
                flat = ops.reshape(corrected, (-1,))
                positive = ops.gather(flat, nearest, 0)
                penalty = ops.softplus(12.0 * (flat - positive + 0.05)) / 12.0
                loss += self.pair_weight * ops.sum(weight * penalty) / (ops.sum(weight) + 1e-6)
        return loss + 0.10 * ops.mean(ops.square(correction))


def strict_load(model, checkpoint):
    missing, unused = ms.load_param_into_net(
        model, ms.load_checkpoint(str(checkpoint)), strict_load=True
    )
    if missing or unused:
        raise ValueError(f"{checkpoint}: missing={missing}, unused={unused}")
    model.set_train(False)
    return model


def alignment_setup(args):
    _, checkpoint, context = load_previous(SimpleNamespace(output_dir=args.reference))
    settings = read_json(args.reference / "matched_false_positives" / "alignment_validation.json")
    profile = settings["profiles"]["both_widths"]
    return checkpoint, context, load_boundary(args.reference), profile


def unpack(model, images):
    probabilities, output = [], []
    for image in images:
        logits, secondary = model(Tensor(np.ascontiguousarray(image[None])))
        probabilities.append(expit(logits.asnumpy()[0, 0]))
        output.append(secondary.asnumpy()[0])
    return probabilities, output


def rankings(images, probabilities, context, boundary, profile):
    return [aligned_ranking(ranking, profile["offset_yx"])
            for ranking in previous_rankings(images, probabilities, boundary, context)]


def center_prior(ranking, fraction):
    priority, candidates, locked, original_area = ranking
    if locked.any() or len(candidates) != len(priority):
        raise ValueError("expected the existing whole-image ranking")
    kth = len(priority) - round(original_area * fraction)
    cutoff = np.partition(priority, kth)[kth]
    return (priority - cutoff).reshape(locked.shape).astype(np.float32)


def patches(features, priors, widths, steps, seed, local):
    rng = np.random.default_rng(seed)
    slices = np.arange(len(features))
    for step in range(steps):
        if step % len(slices) == 0:
            rng.shuffle(slices)
        index = int(slices[step % len(slices)])
        top, left = rng.integers(0, priors[index].shape[0] - PATCH + 1, size=2)
        rows, cols = slice(top, top + PATCH), slice(left, left + PATCH)
        prior = priors[index][rows, cols]
        truth = widths[step % len(widths)][index, 0, rows, cols]
        if local:
            missed = truth & (prior < 0)
            close_to_missed, (near_y, near_x) = distance_transform_edt(~missed, return_indices=True)
            distance = distance_transform_edt(~truth)
        else:
            distance, (near_y, near_x) = distance_transform_edt(~truth, return_indices=True)
        near_y = np.clip(near_y, 0, PATCH - 1)
        near_x = np.clip(near_x, 0, PATCH - 1)
        near = (near_y * PATCH + near_x).astype(np.int32)
        nearby_background = (distance > 0) & (distance <= 2)
        if local:
            hard = (nearby_background & (prior >= 0) & (prior <= 0.20)
                    & (close_to_missed <= 6) & missed[near_y, near_x]
                    & (prior[near_y, near_x] >= -0.20))
        else:
            hard = (nearby_background & (prior >= -0.10)
                    & (prior[near_y, near_x] <= prior + 0.12))
        weight = np.zeros_like(prior)
        weight[2:-2, 2:-2] = hard[2:-2, 2:-2]
        yield tuple(Tensor(np.ascontiguousarray(value)) for value in (
            features[index][None, :, rows, cols], prior[None, None], truth[None, None].astype(np.float32),
            near.ravel(), weight.ravel(),
        ))


def corrected_masks(ranked, deltas, fraction):
    return [rank_mask((rank[0] + delta.ravel(), *rank[1:]), fraction)
            for rank, delta in zip(ranked, deltas, strict=True)]


def boundary_bands(targets):
    return [~target[0] & (distance_transform_edt(~target[0]) <= 2) for target in targets]


def assess(masks, targets, bands):
    rows = score(masks, targets, 0.5)
    metrics = summarize(rows)
    metrics["near_false_positive_total"] = sum(
        int(np.count_nonzero(mask & band)) for mask, band in zip(masks, bands, strict=True)
    )
    return metrics, rows


def verify_data(args, split):
    protocol = read_json(args.reference / "protocol.json")
    names = ("volume", "labels")
    hashes = {f"{split}_{name}_sha256": sha256(args.data_dir / f"{split}-{name}.tif") for name in names}
    if any(protocol[key] != digest for key, digest in hashes.items()):
        raise ValueError(f"{split} TIFF inputs differ from the existing matched evaluation")
    return hashes


def select(args):
    start = perf_counter()
    destination = args.out / "selection.json"
    if destination.exists():
        raise FileExistsError(destination)
    hashes = verify_data(args, "train")
    checkpoint, context, boundary, profile = alignment_setup(args)
    fraction = profile["area_fraction"]
    model = strict_load(UNet(), checkpoint)
    model.head = FeatureOutput(model.head)
    images, targets = read_split(args.data_dir, "train")
    train, validation = images[TRAIN_SLICES], images[VALIDATION_SLICES]
    train_widths = label_widths(targets[TRAIN_SLICES])
    val_widths = label_widths(targets[VALIDATION_SLICES])
    val_bands = [boundary_bands(labels) for labels in val_widths]
    train_probabilities, train_features = unpack(model, train)
    priors = [center_prior(rank, fraction)
              for rank in rankings(train, train_probabilities, context, boundary, profile)]
    val_probabilities, val_features = unpack(model, validation)
    val_ranked = rankings(validation, val_probabilities, context, boundary, profile)
    masks = [rank_mask(rank, fraction) for rank in val_ranked]

    def score_validation(candidate):
        return {name: assess(candidate, targets, bands)[0]
                for name, targets, bands in zip(WIDTHS, val_widths, val_bands, strict=True)}

    baseline = score_validation(masks)
    for width, values in baseline.items():
        print(f"BASE val={width} P={values['precision']:.6f} D={values['dice']:.6f} "
              f"R={values['recall']:.6f} near_fp={values['near_false_positive_total']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results, selected = {}, {}
    local = args.objective == "swap"
    for arm, weight in ARMS[args.objective].items():
        ms.set_seed(args.seed)
        head = ResidualHead()
        optimizer = nn.Adam(head.trainable_params(), learning_rate=0.001)
        train_step = nn.TrainOneStepCell(FitLoss(head, weight, local), optimizer)
        train_step.set_train(True)
        stages, best = [], None
        samples = patches(train_features, priors, train_widths, max(args.steps), args.seed, local)
        for step, batch in enumerate(samples, 1):
            loss = float(train_step(*batch).asnumpy())
            if not np.isfinite(loss):
                raise ValueError(f"{arm} step {step}: nonfinite loss")
            if step not in args.steps:
                continue
            head.set_train(False)
            deltas = [head(Tensor(features[None])).asnumpy()[0] for features in val_features]
            candidate = corrected_masks(val_ranked, deltas, fraction)
            if any(int(one.sum()) != int(two.sum()) for one, two in zip(candidate, masks, strict=True)):
                raise ValueError("the candidate changed the predicted area")
            metrics = score_validation(candidate)
            guard = min(metrics[name][key] - baseline[name][key] for name in WIDTHS for key in QUALITY)
            stress_gain = np.mean([metrics[name]["precision"] - baseline[name]["precision"]
                                   for name in WIDTHS[1:]])
            near_gain = sum(baseline[name]["near_false_positive_total"] - metrics[name]["near_false_positive_total"]
                            for name in WIDTHS[1:])
            eligible = guard >= 0 and stress_gain > 0 and near_gain > 0
            stage = {"step": step, "loss": loss, "eligible": bool(eligible), "metrics": metrics,
                     "worst_dice_recall_gain": guard, "stress_precision_gain": float(stress_gain),
                     "stress_near_fp_reduction": near_gain}
            stages.append(stage)
            print(f"VAL {arm} step={step} loss={loss:.6f} stress_delta_P={stress_gain * 100:+.4f}pp "
                  f"worst_delta_D_R={guard * 100:+.4f}pp stress_near_fp_reduction={near_gain} "
                  f"eligible={str(eligible).lower()}", flush=True)
            if eligible and (best is None or stress_gain > best["stress_precision_gain"]):
                best = stage
                best_parameters = [{"name": name, "data": Tensor(parameter.asnumpy())}
                                   for name, parameter in head.parameters_and_names()]
            train_step.set_train(True)
        if best is not None:
            path = args.out / f"{arm}.ckpt"
            ms.save_checkpoint(best_parameters, str(path))
            selected[arm] = {**best, "checkpoint": path.name, "sha256": sha256(path)}
        results[arm] = stages

    write_json(destination, {
        "device": args.device, "mindspore": ms.__version__, "seed": args.seed, "steps": args.steps,
        "objective": args.objective,
        "training_slices": "1-24", "validation_slices": "26-30", "alignment": profile["offset_yx"],
        "area_fraction": fraction, "data_hashes": hashes, "backbone_sha256": sha256(checkpoint),
        "baseline": baseline, "results": results, "selected": selected,
    })
    print(f"SELECT eligible_arms={','.join(selected) or 'none'} seconds={perf_counter() - start:.1f}", flush=True)


def evaluate(args):
    selection = read_json(args.out / "selection.json")
    arms = selection["selected"]
    if not arms:
        print("TEST skipped: no arm met the validation gate", flush=True)
        return
    destination = args.out / "test.json"
    if destination.exists():
        raise FileExistsError(destination)
    hashes = verify_data(args, "test")
    checkpoint, context, boundary, profile = alignment_setup(args)
    fraction = profile["area_fraction"]
    if (fraction != selection["area_fraction"] or profile["offset_yx"] != selection["alignment"]
            or sha256(checkpoint) != selection["backbone_sha256"]):
        raise ValueError("the baseline changed after validation selection")
    images, targets = read_split(args.data_dir, "test")
    bands = boundary_bands(targets)
    comparison = read_json(args.reference / "baseline.json")["open_keras_unet"]
    reference = read_json(args.reference / "matched_false_positives" / "alignment_test.json")["metrics"]["both_widths"]
    cases, metrics = {}, {}
    bench = {}
    for arm, chosen in arms.items():
        weights = args.out / chosen["checkpoint"]
        if sha256(weights) != chosen["sha256"]:
            raise ValueError(f"{arm} checkpoint changed after validation selection")
        head = strict_load(ResidualHead(), weights)
        model = strict_load(UNet(), checkpoint)
        model.head = CorrectionOutput(model.head, head)
        start = perf_counter()
        probabilities, deltas = unpack(model, images)
        bench[arm] = perf_counter() - start
        ranked = rankings(images, probabilities, context, boundary, profile)
        baseline = [rank_mask(rank, fraction) for rank in ranked]
        candidate = corrected_masks(ranked, deltas, fraction)
        if any(int(one.sum()) != int(two.sum()) for one, two in zip(candidate, baseline, strict=True)):
            raise ValueError(f"{arm} changed the predicted area")
        base, baseline_rows = assess(baseline, targets, bands)
        if any(abs(base[key] - reference[key]) > 0.0001 for key in (*QUALITY, "precision")):
            raise ValueError("the frozen baseline did not reproduce within 0.01 pp")
        metrics["alignment"], cases["alignment"] = base, baseline_rows
        value, cases[arm] = assess(candidate, targets, bands)
        value["target_met"] = (value["precision"] > comparison["precision"]
                               and all(value[key] >= max(base[key], reference[key]) for key in QUALITY)
                               and value["near_false_positive_total"] < base["near_false_positive_total"])
        metrics[arm] = value
    for name, values in metrics.items():
        print(f"TEST {name} P={values['precision']:.8f} D={values['dice']:.8f} "
              f"R={values['recall']:.8f} near_fp={values['near_false_positive_total']} "
              f"target_met={str(values.get('target_met', False)).lower()}", flush=True)
    write_rows(args.out / "test_per_slice.csv", cases)
    write_json(destination, {
        "device": args.device, "test_slices": len(targets), "data_hashes": hashes,
        "forwards_per_slice_per_arm": 1, "fixed_area_per_slice": True,
        "model_seconds_including_first_graph": bench, "metrics": metrics,
        "open_keras_unet": comparison,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "evaluate"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/isbi2012"))
    parser.add_argument("--reference", type=Path, default=Path("runs/isbi2012/matched_control"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("CPU", "Ascend"), default="CPU")
    parser.add_argument("--objective", choices=ARMS, default="region")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, nargs="+", default=(48, 96))
    args = parser.parse_args()
    if min(args.steps) < 1:
        parser.error("steps must be positive")
    ms.set_device(args.device)
    ms.set_context(mode=ms.GRAPH_MODE)
    {"select": select, "evaluate": evaluate}[args.action](args)


if __name__ == "__main__":
    main()
