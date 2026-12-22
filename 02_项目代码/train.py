"""Train and evaluate a MindSpore U-Net on the official ISBI 2012 TIFF volumes."""

import argparse
import csv
import json
import os
import stat
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn
from PIL import Image, ImageSequence
from scipy.ndimage import binary_dilation
from scipy.special import expit

from vision_model import MembraneLoss, UNet


VOLUME_SHAPE = (30, 512, 512)
PATCH_SIZE = 256
TRAIN_SLICES = slice(0, 24)
VALIDATION_SLICES = slice(25, 30)
SCORES = ("dice", "precision", "recall")


def read_volume(path: Path) -> np.ndarray:
    with Image.open(path) as stack:
        slices = np.stack([np.array(frame) for frame in ImageSequence.Iterator(stack)])
    if slices.shape != VOLUME_SHAPE or slices.dtype != np.uint8:
        raise ValueError(f"{path.name}: expected an 8-bit TIFF with shape {VOLUME_SHAPE}")
    return slices


def read_split(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    images = read_volume(data_dir / f"{split}-volume.tif")
    labels = read_volume(data_dir / f"{split}-labels.tif")
    if not np.all((labels == 0) | (labels == 255)):
        raise ValueError(f"{split}-labels.tif: expected binary 0/255 annotations")
    return images[:, None].astype(np.float32) / 255.0, (labels[:, None] == 0)


def tile_slices(stack: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            stack[:, :, top : top + PATCH_SIZE, left : left + PATCH_SIZE]
            for top in (0, PATCH_SIZE)
            for left in (0, PATCH_SIZE)
        ]
    )


def batches(images, labels, batch_size, rng):
    order = rng.permutation(len(images))
    for offset in range(0, len(images), batch_size):
        pairs = []
        for index in order[offset : offset + batch_size]:
            pair = np.stack((images[index], labels[index]))
            pair = np.rot90(pair, int(rng.integers(4)), axes=(-2, -1))
            if rng.integers(2):
                pair = pair[..., ::-1]
            pairs.append(pair)
        batch = np.stack(pairs)
        yield Tensor(np.ascontiguousarray(batch[:, 0])), Tensor(
            np.ascontiguousarray(batch[:, 1])
        )


def measure_mask(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    correct = np.count_nonzero(prediction & target)
    predicted = np.count_nonzero(prediction)
    labelled = np.count_nonzero(target)
    return {
        "dice": 2 * correct / (predicted + labelled),
        "precision": correct / predicted if predicted else 0.0,
        "recall": correct / labelled,
    }


def recover_boundary(
    probability: np.ndarray, radius: int, weak_probability: float
) -> np.ndarray:
    seeds = probability >= 0.5
    if radius == 0:
        return seeds
    near_seeds = binary_dilation(seeds, iterations=radius)
    return seeds | (near_seeds & (probability >= weak_probability))


def predict_slice(
    model: UNet,
    image: np.ndarray,
    boundary_radius: int = 0,
    weak_probability: float = 0.30,
) -> np.ndarray:
    logits = model(Tensor(image[None])).asnumpy()[0, 0]
    if boundary_radius:
        return recover_boundary(expit(logits), boundary_radius, weak_probability)
    return logits >= 0.0


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def fit(args: argparse.Namespace) -> None:
    images, labels = read_split(args.data_dir, "train")
    train_images = tile_slices(images[TRAIN_SLICES])
    train_labels = tile_slices(labels[TRAIN_SLICES])
    validation = list(zip(images[VALIDATION_SLICES], labels[VALIDATION_SLICES]))
    args.output_dir.mkdir(parents=True)

    ms.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = UNet()
    loss = MembraneLoss(add_dice=args.loss == "bce_dice")
    optimizer = nn.Adam(model.trainable_params(), learning_rate=args.learning_rate)
    train_step = nn.TrainOneStepCell(nn.WithLossCell(model, loss), optimizer)

    settings = {
        "loss": args.loss,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "device": args.device,
        "mindspore": ms.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "training_slices": "1-24",
        "validation_slices": "26-30",
        "training_patches": len(train_images),
        "parameters": sum(parameter.size for parameter in model.trainable_params()),
        "threshold": 0.5,
    }
    write_json(args.output_dir / "config.json", settings)
    print(json.dumps(settings, sort_keys=True), flush=True)

    best_dice, best_epoch = -1.0, 0
    checkpoint = args.output_dir / "best.ckpt"
    temporary_checkpoint = args.output_dir / "next.ckpt"
    train_start = perf_counter()
    with (args.output_dir / "history.csv").open("w", encoding="utf-8", newline="") as report:
        history = csv.writer(report)
        history.writerow(("epoch", "train_loss", "validation_dice", "seconds"))
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            train_step.set_train(True)
            total_loss = 0.0
            for batch_images, batch_labels in batches(
                train_images, train_labels, args.batch_size, rng
            ):
                value = float(train_step(batch_images, batch_labels).asnumpy())
                if not np.isfinite(value):
                    raise RuntimeError(f"non-finite loss at epoch {epoch}: {value}")
                total_loss += value * batch_images.shape[0]

            train_loss = total_loss / len(train_images)
            model.set_train(False)
            validation_dice = float(
                np.mean(
                    [
                        measure_mask(predict_slice(model, image), mask[0])["dice"]
                        for image, mask in validation
                    ]
                )
            )
            if validation_dice > best_dice:
                best_dice, best_epoch = validation_dice, epoch
                ms.save_checkpoint(model, str(temporary_checkpoint))
                # MindSpore makes checkpoints read-only, which blocks replacement on Windows.
                temporary_checkpoint.chmod(stat.S_IREAD | stat.S_IWRITE)
                temporary_checkpoint.replace(checkpoint)

            elapsed = perf_counter() - start
            history.writerow((epoch, train_loss, validation_dice, elapsed))
            report.flush()
            print(
                f"epoch={epoch:02d}/{args.epochs:02d} loss={train_loss:.6f} "
                f"val_dice={validation_dice:.6f} seconds={elapsed:.2f}", flush=True
            )

    summary = {
        "best_epoch": best_epoch,
        "best_validation_dice": best_dice,
        "seconds": perf_counter() - train_start,
    }
    write_json(args.output_dir / "fit_summary.json", summary)
    print(f"FIT COMPLETE {json.dumps(summary)}", flush=True)


def evaluate(args: argparse.Namespace) -> None:
    images, labels = read_split(args.data_dir, "test")
    model = UNet()
    weights = ms.load_checkpoint(str(args.checkpoint))
    missing, unused = ms.load_param_into_net(model, weights, strict_load=True)
    if missing or unused:
        raise ValueError(f"checkpoint does not match U-Net: missing={missing}, unused={unused}")
    model.set_train(False)
    args.output_dir.mkdir(parents=True)

    rows = []
    for index, (image, label) in enumerate(zip(images, labels), 1):
        start = perf_counter()
        prediction = predict_slice(
            model, image, args.boundary_radius, args.weak_probability
        )
        elapsed_ms = 1000 * (perf_counter() - start)
        rows.append(
            {"slice": index, **measure_mask(prediction, label[0]), "inference_ms": elapsed_ms}
        )
        if index == 1:
            Image.fromarray(prediction.astype(np.uint8) * 255).save(
                args.output_dir / "slice01_prediction.png"
            )

    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=("slice", *SCORES, "inference_ms"))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "slices": len(rows),
        "device": args.device,
        "threshold": 0.5,
        **{f"mean_{metric}": float(np.mean([row[metric] for row in rows])) for metric in SCORES},
        "median_inference_ms": float(np.median([row["inference_ms"] for row in rows])),
    }
    if args.boundary_radius:
        summary["boundary_radius_px"] = args.boundary_radius
        summary["boundary_weak_probability"] = args.weak_probability
    write_json(args.output_dir / "summary.json", summary)
    print(f"TEST COMPLETE {json.dumps(summary)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with ISBI TIFF files")
    parser.add_argument("--device", choices=("CPU", "Ascend", "GPU"), default="CPU")
    commands = parser.add_subparsers(dest="action", required=True)

    train = commands.add_parser("fit", help="train and select a checkpoint using validation Dice")
    train.add_argument("--output-dir", type=Path, required=True, help="new directory for this run")
    train.add_argument("--loss", choices=("bce", "bce_dice"), required=True)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(run=fit)

    test = commands.add_parser("evaluate", help="evaluate a fixed checkpoint on the test volume")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--output-dir", type=Path, required=True, help="new directory for test metrics")
    test.add_argument("--boundary-radius", type=int, choices=(0, 1, 2), default=0,
                      help="fill nearby weak membrane responses within this radius")
    test.add_argument("--weak-probability", type=float, default=0.30,
                      help="minimum probability for a pixel adjacent to the membrane mask")
    test.set_defaults(run=evaluate)

    args = parser.parse_args()
    if args.action == "fit" and (args.epochs < 1 or args.batch_size < 1):
        parser.error("--epochs and --batch-size must be positive")
    if args.action == "evaluate" and not 0 < args.weak_probability < 0.5:
        parser.error("--weak-probability must be between 0 and 0.5")
    ms.set_device(args.device)
    ms.set_context(mode=ms.GRAPH_MODE)
    args.run(args)


if __name__ == "__main__":
    main()
