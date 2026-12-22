"""Calibrate separate add/remove bands for the verified two-decoder prediction."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from refine_isbi_high_precision import read_json
from refine_isbi_precision import rank_mask
from refine_isbi_single_pass import WIDTHS, label_widths
from runs.isbi2012.boundary_ranking.decoder_reversal import PREVIOUS, ROOT
from runs.isbi2012.boundary_ranking.structure import DATA, PRIOR, details, pixel_metrics
from train import VALIDATION_SLICES, read_split, write_json


def cases_from_arrays(fields):
    return [(base, gap, distance, delta, gaussian_filter(delta, 1.25)) for base, gap, distance, delta in
            zip(fields['base'], fields['gap'], fields['distance'], fields['delta'], strict=True)]


def load_cases(replay, split):
    with np.load(replay / f'{split}_fields.npz') as arrays:
        return cases_from_arrays(arrays), arrays['after']


def apply(case, profile):
    base, gap, distance, delta, smooth = case
    can_remove = base & (distance <= profile['remove'])
    can_add = ~base & (distance <= profile['add'])
    active = can_remove | can_add
    consensus = (1 - profile['smooth']) * delta + profile['smooth'] * smooth
    priority = gap + profile['weight'] * consensus
    ranking = (priority.ravel(), np.flatnonzero(active), base & ~active, int(base.sum()))
    mask = rank_mask(ranking, profile['area'])
    if mask.sum() != round(int(base.sum()) * profile['area']) or np.any((mask ^ base) & ~active):
        raise ValueError('Mask violated the selected area or the edit bands')
    return mask


def bands(truth):
    return np.stack([(~mask[0]) & (distance_transform_edt(~mask[0]) <= 2) for mask in truth])


def near_fp(masks, band):
    return int((masks & band).sum())


def select(args):
    _, labels = read_split(DATA, 'train')
    cases, previous = load_cases(args.replay, 'validation')
    raw = np.stack([case[0] for case in cases])
    widths = label_widths(labels[VALIDATION_SLICES])
    positions = [bands(truth) for truth in widths]
    anchors = [pixel_metrics(previous, truth) for truth in widths]
    baseline = [pixel_metrics(raw, truth) for truth in widths]
    previous_near = [near_fp(previous, band) for band in positions]
    options = []
    for add, remove, weight, smoothing, area in product((1.5, 2.0, 3.0, 4.0), (2, 3, 4),
                                                        (0.35, 0.7, 1.15), (0.0, 0.5), (0.99, 1.0)):
        profile = {'add': add, 'remove': remove, 'weight': weight, 'smooth': smoothing, 'area': area}
        masks = np.stack([apply(case, profile) for case in cases])
        metrics = [pixel_metrics(masks, truth) for truth in widths]
        deltas = [near_fp(masks, band) - ref for band, ref in zip(positions, previous_near, strict=True)]
        guard = min(candidate[key] - before[key] for candidate, before in zip(metrics[:2], anchors[:2], strict=True)
                    for key in ('precision', 'recall', 'dice'))
        stress = min(metrics[2][key] - baseline[2][key] for key in ('dice', 'recall'))
        eligible = guard >= -1e-12 and min(deltas[:2]) < 0 and max(deltas[:2]) <= 0 and stress >= -0.001
        gain = float(np.mean([after['precision'] - before['precision'] for after, before in
                              zip(metrics[:2], anchors[:2], strict=True)]))
        options.append({**profile, 'near_delta': deltas, 'guard': guard, 'stress_guard': stress,
                        'gain': gain, 'eligible': eligible, 'metrics': dict(zip(WIDTHS, metrics, strict=True))})
    eligible = [row for row in options if row['eligible']]
    best = max(eligible, key=lambda row: (row['gain'], -sum(row['near_delta'][:2]))) if eligible else None
    write_json(args.out / 'validation.json', {'selected': best, 'profiles': options, 'previous_near': previous_near})
    print(f'VAL edge_budget profiles={len(options)} eligible={len(eligible)}', flush=True)
    print(f'SELECT edge_budget {best}', flush=True)


def evaluate_cases(name, cases, prior, truth, masks, output):
    before = np.stack([case[0] for case in cases])
    rows, report = [], {}
    targets = read_json(PRIOR / 'baseline.json')['open_keras_unet']['precision']
    latest = read_json(PREVIOUS / 'test.json')['metrics']['decoder']
    for method, candidate in {'incumbent': before, 'previous_decoder': prior, 'candidate': masks}.items():
        scores = pixel_metrics(candidate, truth)
        per_slice = details(method, candidate, truth, before)
        rows.extend(per_slice)
        counts = {key: sum(row[key] for row in per_slice) for key in ('false_positive', 'near_fp', 'mid_fp', 'far_fp')}
        report[method] = {**scores, **counts}
        print(f'TEST {name}/{method} slices={len(truth)} P={scores["precision"]:.8f} D={scores["dice"]:.8f} '
              f'R={scores["recall"]:.8f} near_fp={counts["near_fp"]}', flush=True)
    metrics = report['candidate']
    absolute = all(metrics[key] >= latest[key] for key in ('dice', 'recall'))
    relative = all(metrics[key] >= max(report['previous_decoder'][key], report['incumbent'][key]) for key in ('dice', 'recall'))
    guard = absolute and relative
    gate = metrics['precision'] > targets and guard and metrics['near_fp'] < report['incumbent']['near_fp']
    with (output / f'{name}_per_slice.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / f'{name}.json', {'metrics': report, 'goal': gate, 'quality_held': guard,
               'quality_held_relative': relative, 'quality_held_absolute': absolute,
               'precision_target': targets, 'dice_floor': latest['dice'], 'recall_floor': latest['recall']})
    print(f'CHECK {name} goal={gate} quality_held={guard}', flush=True)


def test(args):
    validation = read_json(args.out / 'validation.json')
    profile = validation['selected']
    name = 'historical'
    if args.native_exploration:
        candidates = [row for row in validation['profiles'] if row['guard'] >= -1e-12
                      and min(row['near_delta'][:2]) < 0 and max(row['near_delta'][:2]) <= 0]
        profile = max(candidates, key=lambda row: (row['gain'], -sum(row['near_delta'][:2]))) if candidates else None
        name = 'native_exploration'
        write_json(args.out / 'native_selection.json', {'selected': profile, 'profiles': len(candidates)})
        print(f'SELECT native_exploration {profile}', flush=True)
    if profile is None:
        print('TEST edge_budget skipped: no validation-selected profile', flush=True)
        return
    _, labels = read_split(DATA, 'test')
    cases, previous = load_cases(args.replay, 'historical')
    masks = np.stack([apply(case, profile) for case in cases])
    evaluate_cases(name, cases, previous, labels, masks, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('select', 'test'))
    parser.add_argument('--replay', type=Path, default=ROOT / 'decoder_reversal')
    parser.add_argument('--out', type=Path, default=ROOT / 'edge_budget')
    parser.add_argument('--native-exploration', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {'select': select, 'test': test}[args.stage](args)


if __name__ == '__main__':
    main()
