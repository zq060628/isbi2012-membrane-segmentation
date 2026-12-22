"""Reproduce the fixed decoder intervention and account for changes by annotation shell."""

import argparse
import csv
from pathlib import Path

import mindspore as ms
import numpy as np
from scipy.ndimage import distance_transform_edt

from compare_isbi import sha256, verify_protocol
from refine_isbi_high_precision import read_json
from refine_isbi_single_pass import WIDTHS, label_widths
from runs.isbi2012.boundary_ranking.experiment import strict_load
from runs.isbi2012.boundary_ranking.structure import (
    DATA, PRIOR, Reference, StructureDecoder, details, infer, load_trained, pixel_metrics, refined_mask,
)
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json
from vision_model import UNet


ROOT = Path('runs/isbi2012/boundary_ranking')
PREVIOUS = ROOT / 'structure'
MODELARTS = Path('runs/isbi2012/modelarts/bce_dice/best.ckpt')


def decoder(prior=PRIOR, directory=PREVIOUS):
    ref = Reference(prior)
    chosen = read_json(directory / 'decoder_validation.json')['selected']
    checkpoint = directory / chosen['checkpoint']
    if sha256(checkpoint) != chosen['sha256']:
        raise ValueError('Decoder checkpoint does not match the previous selection')
    model = load_trained(StructureDecoder(strict_load(UNet(), ref.checkpoint)), checkpoint)
    return ref, model, chosen


def same_metrics(observed, expected):
    return all(abs(value - expected[name]) < 1e-12 for name, value in observed.items())


def capture_fields(path, images, ref, model, chosen):
    cases, _ = infer(model, images, ref)
    base = np.stack([case[0][0] for case in cases])
    after = np.stack([refined_mask(case, chosen) for case in cases])
    np.savez_compressed(path, base=base, after=after,
                        gap=np.stack([case[0][1] for case in cases]).astype(np.float32),
                        distance=np.stack([case[0][2] for case in cases]).astype(np.float32),
                        delta=np.stack([case[1] for case in cases]).astype(np.float32))
    return base, after


def inspect_split(args, name, images, truth, ref, model, chosen):
    base, after = capture_fields(args.out / f'{name}_fields.npz', images, ref, model, chosen)
    widths = dict(zip(WIDTHS, label_widths(truth), strict=True)) if name == 'validation' else {'historical': truth}
    rows, result = [], {}
    for label_name, targets in widths.items():
        before_metric = pixel_metrics(base, targets)
        after_metric = pixel_metrics(after, targets)
        before_rows = details('before', base, targets, base)
        after_rows = details('decoder', after, targets, base)
        metric_delta = {key: after_metric[key] - before_metric[key] for key in before_metric}
        result[label_name] = {'before': before_metric, 'after': after_metric, 'change': metric_delta}
        start = 26 if name == 'validation' else 1
        for index, (before, update) in enumerate(zip(before_rows, after_rows, strict=True), start):
            row = {'split': name, 'style': label_name, 'slice': index, 'swaps': update['swaps'],
                   'added_true': update['added_true'], 'removed_true': update['removed_true']}
            for key in ('precision', 'dice', 'recall', 'near_fp', 'mid_fp', 'far_fp'):
                row[f'delta_{key}'] = update[key] - before[key]
            rows.append(row)
        net = sum(row['added_true'] - row['removed_true'] for row in after_rows)
        near = sum(b['near_fp'] - a['near_fp'] for a, b in zip(before_rows, after_rows, strict=True))
        print(f'REPLAY {name}/{label_name} slices={len(truth)} delta_P_pp={100 * metric_delta["precision"]:+.5f} '
              f'delta_D_pp={100 * metric_delta["dice"]:+.5f} delta_R_pp={100 * metric_delta["recall"]:+.5f} '
              f'net_true={net:+d} delta_near_fp={near:+d}', flush=True)
    if name == 'validation':
        stored = read_json(PREVIOUS / 'decoder_validation.json')
        for style, baseline in zip(widths, stored['reference'], strict=True):
            assert same_metrics(result[style]['before'], baseline)
            assert same_metrics(result[style]['after'], chosen['metrics'][style])
        areas = np.stack([mask[:, 0] for mask in widths.values()])
        layers = dict(zip(WIDTHS, (areas[0], areas[1] & ~areas[0], areas[2] & ~areas[1]), strict=True))
        layers['outside_widen_2'] = ~areas[2]
        added, removed = after & ~base, base & ~after
        shell_results = []
        for layer, ring in layers.items():
            for index, (one, two) in enumerate(zip(added & ring, removed & ring, strict=True), 26):
                shell_results.append({'shell': layer, 'slice': index, 'added': int(one.sum()), 'removed': int(two.sum())})
            number_add, number_rm = int((added & ring).sum()), int((removed & ring).sum())
            print(f'SHELL {layer} add={number_add} remove={number_rm} delta={number_add-number_rm:+d}', flush=True)
        with (args.out / 'validation_shells.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(shell_results[0]))
            writer.writeheader()
            writer.writerows(shell_results)
    else:
        stored = read_json(PREVIOUS / 'test.json')['metrics']
        assert same_metrics(result['historical']['before'], stored['incumbent'])
        assert same_metrics(result['historical']['after'], stored['decoder'])
        # Report where the real test labels place the changed pixels, including retained thick interiors.
        within = np.stack([distance_transform_edt(mask[0]) for mask in truth])
        for low, high in ((0, 1), (1, 2), (2, 4), (4, np.inf)):
            ring = (within > low) & (within <= high)
            add, remove = int((after & ~base & ring).sum()), int((base & ~after & ring).sum())
            print(f'TEST_TRUE_DEPTH ({low},{high}] add={add} remove={remove} delta={add-remove:+d}', flush=True)
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'decoder_reversal')
    parser.add_argument('--training-fields', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ms.set_device('CPU')
    ms.set_context(mode=ms.GRAPH_MODE)
    verify_protocol(argparse.Namespace(data_dir=DATA, output_dir=PRIOR, checkpoint=MODELARTS))
    ref, model, chosen = decoder()
    images, truth = read_split(DATA, 'train')
    if args.training_fields:
        capture_fields(args.out / 'training_fields.npz', images[TRAIN_SLICES], ref, model, chosen)
        print(f'CACHE training_images={len(images[TRAIN_SLICES])} fixed_decoder={chosen["sha256"]}', flush=True)
        return
    valid_rows, valid = inspect_split(args, 'validation', images[VALIDATION_SLICES], truth[VALIDATION_SLICES], ref, model, chosen)
    images, truth = read_split(DATA, 'test')
    test_rows, test = inspect_split(args, 'historical', images, truth, ref, model, chosen)
    with (args.out / 'paired.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(valid_rows[0]))
        writer.writeheader()
        writer.writerows(valid_rows + test_rows)
    write_json(args.out / 'replay.json', {'checkpoint': chosen['sha256'], 'validation': valid, 'historical': test})
    print('CHECK prior_validation_and_historical_scores_reproduced=true same_pixel_area_each_slice=true', flush=True)


if __name__ == '__main__':
    main()
