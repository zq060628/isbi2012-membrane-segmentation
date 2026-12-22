"""Train an ISBI boundary head and compare it with an equally sized binary head."""

import argparse
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from compare_isbi import load_model, score, sha256, summarize, verify_protocol, write_rows
from refine_isbi_high_precision import current_rankings, load_previous, quality_delta, read_json, validation_metrics
from refine_isbi_precision import load_boundary, rank_mask
from refine_isbi_single_pass import WIDTHS, label_widths
from target_isbi_false_positives import aligned_ranking, read_rows, verify_rows
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


RADII = (2, 3)
WEIGHTS = (0.025, 0.05, 0.10, 0.20, 0.35)
TRAIN_STAGES = (4, 12, 24)
PATCH = 48
PATCHES_PER_SLICE = 8
BATCH_SIZE = 8
KINDS = ("binary_head", "distance_head")
SEED = 20261205


class BoundaryHead(nn.Cell):
    """Use a three-pixel neighborhood of the existing 32 full-resolution features."""

    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(32, 32, 3, pad_mode="same", group=32)
        self.mix = nn.Conv2d(32, 8, 1, has_bias=True)
        self.output = nn.Conv2d(8, 1, 1, has_bias=True)
        self.activation = nn.ReLU()

    def construct(self, features):
        return self.output(self.activation(self.mix(self.depthwise(features))))


class FeaturesAndLogits(nn.Cell):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def construct(self, image):
        early, decoded = self.backbone.full_resolution_features(image)
        return self.backbone.head(decoded), ops.concat((early, decoded), axis=1)


class HeadsLoss(nn.Cell):
    def __init__(self, binary, distance):
        super().__init__()
        self.binary = binary
        self.distance = distance
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.geometry = nn.SmoothL1Loss(beta=0.2, reduction="none")

    def construct(self, features, targets):
        # The one-pixel margin gives the patch interior the full-image convolution context.
        binary = self.binary(features)[:, :, 1:-1, 1:-1]
        predicted = ops.tanh(self.distance(features)[:, :, 1:-1, 1:-1])
        membrane = targets[:, 0:1, 1:-1, 1:-1]
        signed = targets[:, 1:2, 1:-1, 1:-1]
        active = targets[:, 2:3, 1:-1, 1:-1]
        error = self.bce(binary, membrane) + self.geometry(predicted, signed)
        return ops.sum(error * active) / ops.sum(active)


class ComparisonNetwork(nn.Cell):
    """Produce one backbone prediction and both experimental controls in the same pass."""

    def __init__(self, features, binary, distance):
        super().__init__()
        self.features = features
        self.binary = binary
        self.distance = distance

    def construct(self, image):
        logits, features = self.features(image)
        return logits, self.binary(features), self.distance(features)


def setup(args):
    _, checkpoint, context = load_previous(args)
    matched = args.output_dir / "matched_false_positives"
    alignment = read_json(matched / "alignment_validation.json")["profiles"]["both_widths"]
    return matched, FeaturesAndLogits(load_model(checkpoint)), load_boundary(args.output_dir), context, alignment


def original_geometry(image, logits, boundary, context, alignment):
    probability = expit(logits.asnumpy()[0, 0])
    _, raw_ranking, _ = current_rankings(image, probability, boundary, context)
    ranking = aligned_ranking(raw_ranking, alignment["offset_yx"])
    mask = rank_mask(ranking, alignment["area_fraction"])
    distance = np.maximum(distance_transform_edt(mask), distance_transform_edt(~mask))
    return mask, ranking[0].reshape(mask.shape), distance


def patch_batches(features, fields, coordinates, rng):
    count = len(features)
    images = rng.permutation(np.repeat(np.arange(count), PATCHES_PER_SLICE))
    height, width = fields.shape[-2:]
    for start in range(0, len(images), BATCH_SIZE):
        patches, labels = [], []
        for index in images[start:start + BATCH_SIZE]:
            ys, xs = coordinates[index]
            point = rng.integers(len(ys))
            top = int(np.clip(ys[point] - PATCH // 2, 0, height - PATCH))
            left = int(np.clip(xs[point] - PATCH // 2, 0, width - PATCH))
            window = np.s_[..., top:top + PATCH, left:left + PATCH]
            patches.append(features[index][window])
            labels.append(fields[index][window])
        yield Tensor(np.stack(patches)), Tensor(np.stack(labels))


def normalized_score(raw, kind):
    if kind == "distance_head":
        return np.tanh(raw.asnumpy()[0, 0])
    return 2 * expit(raw.asnumpy()[0, 0]) - 1


def refine(geometry, evidence, radius, weight):
    base, priority, distance = geometry
    band = distance <= radius
    locked = base & ~band
    ranking = ((priority + weight * evidence).ravel(), np.flatnonzero(band), locked, int(base.sum()))
    result = rank_mask(ranking, 1.0)
    if result.sum() != base.sum() or np.any((result ^ base) & ~band):
        raise ValueError("refinement changed the area or pixels outside the prediction band")
    return result


def feature_data(images, labels, network, boundary, context, alignment):
    features, geometries, fields = [], [], []
    network.set_train(False)
    for image, label in zip(images, labels, strict=True):
        logits, values = network(Tensor(np.ascontiguousarray(image[None])))
        geometry = original_geometry(image, logits, boundary, context, alignment)
        features.append(values.asnumpy()[0])
        geometries.append(geometry)
        truth = label[0]
        signed = (distance_transform_edt(truth) - distance_transform_edt(~truth)) / 4
        fields.append(np.stack((truth, np.clip(signed, -1, 1), geometry[2] <= max(RADII))).astype(np.float32))
    return features, geometries, np.stack(fields)


def save_heads(destination, models, epoch):
    checks = {}
    for kind, model in models.items():
        path = destination / f"{kind}_{epoch:02}.ckpt"
        ms.save_checkpoint(model, str(path))
        checks[kind] = {"weights": path.name, "sha256": sha256(path)}
    return checks


def validation_candidates(models, features, geometries, widths, reference, epoch):
    for kind, model in models.items():
        maps = [normalized_score(model(Tensor(array[None])), kind) for array in features]
        for radius in RADII:
            for weight in WEIGHTS:
                masks = [
                    refine(geometry, evidence, radius, weight)
                    for geometry, evidence in zip(geometries, maps, strict=True)
                ]
                scores = validation_metrics(masks, widths)
                guard = quality_delta(scores, reference, WIDTHS[1:])
                yield {
                    "kind": kind, "epoch": epoch, "radius": radius, "weight": weight,
                    "validation": scores, "minimum_dice_recall_change_widened": guard,
                    "validation_eligible": guard >= -1e-12,
                }


def select_profile(candidates, kind):
    rows = [row for row in candidates if row["kind"] == kind]
    return max(rows, key=lambda row: (
        row["validation_eligible"],
        row["validation"][WIDTHS[2]]["precision"] if row["validation_eligible"]
        else row["minimum_dice_recall_change_widened"],
    ))


def fit(args):
    destination = args.output_dir / "module_a"
    destination.mkdir(exist_ok=True)
    _, network, boundary, context, alignment = setup(args)
    images, labels = read_split(args.data_dir, "train")
    started = perf_counter()
    features, _, fields = feature_data(images[TRAIN_SLICES], labels[TRAIN_SLICES], network, boundary, context, alignment)
    validation, geometries, _ = feature_data(
        images[VALIDATION_SLICES], labels[VALIDATION_SLICES], network, boundary, context, alignment
    )
    widths = label_widths(labels[VALIDATION_SLICES])
    reference = validation_metrics([geometry[0] for geometry in geometries], widths)
    for width in WIDTHS:
        for key in ("precision", "dice", "recall"):
            if abs(reference[width][key] - alignment["validation"][width][key]) > 1e-12:
                raise ValueError(f"the aligned baseline did not reproduce on validation: {width}/{key}")
    print(f"FEATURES train={len(features)} val={len(validation)} aligned_baseline_reproduced=true "
          f"seconds={perf_counter() - started:.2f}", flush=True)
    ms.set_seed(SEED)
    rng = np.random.default_rng(SEED)
    models = {kind: BoundaryHead() for kind in KINDS}
    loss = HeadsLoss(*(models[kind] for kind in KINDS))
    optimizer = nn.Adam(loss.trainable_params(), learning_rate=0.001)
    step = nn.TrainOneStepCell(loss, optimizer)
    coordinates = [np.nonzero(field[2]) for field in fields]
    candidates, checkpoints, losses = [], {}, []
    for epoch in range(1, max(TRAIN_STAGES) + 1):
        step.set_train(True)
        values = []
        for features_batch, labels_batch in patch_batches(features, fields, coordinates, rng):
            values.append(float(step(features_batch, labels_batch).asnumpy()))
        average = float(np.mean(values))
        if not np.isfinite(average):
            raise ValueError(f"non-finite training loss at epoch {epoch}")
        losses.append(average)
        if epoch not in TRAIN_STAGES:
            continue
        step.set_train(False)
        candidates.extend(validation_candidates(models, validation, geometries, widths, reference, epoch))
        checkpoints[epoch] = save_heads(destination, models, epoch)
        print(f"TRAIN epoch={epoch} loss={average:.6f} seconds={perf_counter() - started:.2f}", flush=True)
    profiles = {}
    for kind in KINDS:
        chosen = select_profile(candidates, kind)
        profiles[kind] = {**chosen, **checkpoints[chosen["epoch"]][kind]}
        scores = chosen["validation"][WIDTHS[2]]
        print(f"SELECT {kind} epoch={chosen['epoch']} radius={chosen['radius']} weight={chosen['weight']} "
              f"eligible={chosen['validation_eligible']} val_p={scores['precision']:.8f} "
              f"val_d={scores['dice']:.8f} val_r={scores['recall']:.8f}", flush=True)
    write_json(destination / "validation.json", {
        "seed": SEED, "training_slices": "1–24", "validation_slices": "26–30",
        "reference": reference, "profiles": profiles, "candidates": candidates, "losses": losses,
    })


def load_head(destination, profile):
    path = destination / profile["weights"]
    if sha256(path) != profile["sha256"]:
        raise ValueError(f"checkpoint changed after validation: {path}")
    head = BoundaryHead()
    stored = ms.load_checkpoint(str(path))
    prefix = profile["kind"].removesuffix("_head") + "."
    names = {prefix + key: key for key in head.parameters_dict()}
    if stored.keys() != names.keys():
        raise ValueError(f"checkpoint names do not match the trained auxiliary head: {path}")
    weights = {names[key]: value for key, value in stored.items()}
    missing, unused = ms.load_param_into_net(head, weights, strict_load=True)
    if missing or unused:
        raise ValueError(f"checkpoint does not match the auxiliary head: {path}")
    return head


def evaluate(args):
    destination = args.output_dir / "module_a"
    matched, features, boundary, context, alignment = setup(args)
    profiles = read_json(destination / "validation.json")["profiles"]
    model = ComparisonNetwork(features, *(load_head(destination, profiles[kind]) for kind in KINDS))
    model.set_train(False)
    images, labels = read_split(args.data_dir, "test")
    masks = {kind: [] for kind in ("aligned_reference", *KINDS)}
    near_false = {kind: [] for kind in masks}
    started = perf_counter()
    for image, label in zip(images, labels, strict=True):
        logits, *outputs = model(Tensor(np.ascontiguousarray(image[None])))
        geometry = original_geometry(image, logits, boundary, context, alignment)
        truth = label[0]
        near_background = ~truth & (distance_transform_edt(~truth) <= 2)
        masks["aligned_reference"].append(geometry[0])
        near_false["aligned_reference"].append(int((geometry[0] & near_background).sum()))
        for kind, raw in zip(KINDS, outputs, strict=True):
            profile = profiles[kind]
            result = refine(geometry, normalized_score(raw, kind), profile["radius"], profile["weight"])
            masks[kind].append(result)
            near_false[kind].append(int((result & near_background).sum()))
    scores = {kind: score(masks[kind], labels, 0.5) for kind in masks}
    verify_rows(scores["aligned_reference"], read_rows(matched / "alignment_test_per_slice.csv"))
    write_rows(destination / "test_per_slice.csv", scores)
    threshold = read_json(args.output_dir / "baseline.json")["open_keras_unet"]["precision"]
    summary = {kind: summarize(rows) for kind, rows in scores.items()}
    reference = summary["aligned_reference"]
    for kind, values in summary.items():
        values["false_positive_total"] = sum(row["false_positive"] for row in scores[kind])
        values["false_positive_within_2_px"] = sum(near_false[kind])
        values["meets_precision_dice_recall"] = (
            values["precision"] > threshold and values["dice"] >= reference["dice"]
            and values["recall"] >= reference["recall"]
        )
        print(f"TEST {kind} slices={len(labels)} forwards=1 precision={values['precision']:.8f} "
              f"dice={values['dice']:.8f} recall={values['recall']:.8f} "
              f"near_fp={values['false_positive_within_2_px']} "
              f"target_met={str(values['meets_precision_dice_recall']).lower()}", flush=True)
    write_json(destination / "test.json", {
        "slices": len(labels), "backbone_forwards_per_slice": 1, "aligned_baseline_reproduced": True,
        "equal_area_and_pixels_outside_band_checked": True,
        "open_unet_precision": threshold, "metrics": summary, "seconds": perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("fit").set_defaults(run=fit)
    commands.add_parser("evaluate").set_defaults(run=evaluate)
    args = parser.parse_args()
    verify_protocol(args)
    args.run(args)


if __name__ == "__main__":
    main()
