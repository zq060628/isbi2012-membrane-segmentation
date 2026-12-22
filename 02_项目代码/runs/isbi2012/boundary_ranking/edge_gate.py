"""Learn an independent probability of keeping or adding each candidate membrane pixel."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

from compare_isbi import sha256
from refine_isbi_high_precision import read_json
from refine_isbi_single_pass import WIDTHS, label_widths
from runs.isbi2012.boundary_ranking.decoder_reversal import ROOT
from runs.isbi2012.boundary_ranking.edge_budget import bands, cases_from_arrays, evaluate_cases, load_cases, near_fp
from runs.isbi2012.boundary_ranking.structure import DATA, pixel_metrics
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json


SEED = 20261206
EDIT_RADIUS = 4
STYLE_TARGETS = {'native': (1.0, 0.0), 'mixed': (0.65, 0.35)}


def evidence(case, image, where):
    base, gap, distance, delta, smooth = case
    prior = gap + 0.35 * delta
    mid = gaussian_filter(gap, 2.0)
    dy, dx = np.gradient(mid)
    gray1 = gaussian_filter(image, 1.0)
    gray3 = gaussian_filter(image, 3.0)
    gray8 = gaussian_filter(image, 8.0)
    contrast = np.sqrt(np.maximum(gaussian_filter(image * image, 6.0) - gaussian_filter(image, 6.0) ** 2, 0))
    sharp_y, sharp_x = np.gradient(gray1)
    coherent = uniform_filter((delta > 0).astype(np.float32), 5)
    lines = (base.astype(np.float32), gap, delta, smooth, delta - smooth,
             np.where(base, distance, -distance), mid, gaussian_filter(gap, 5),
             maximum_filter(gap, 5), gaussian_filter(delta, 4), coherent, np.hypot(dy, dx),
             image, gray1, gray3, gray8, gray1 - gray3, (gray1 - gray8) / (0.03 + contrast),
             contrast, np.hypot(sharp_y, sharp_x))
    matrix = np.column_stack([field.ravel()[where] for field in lines]).astype(np.float32)
    # The fixed logit puts the proven decoder first. Boosting learns a correction to that score.
    original = np.clip(9.0 * prior.ravel()[where], -4.0, 4.0).astype(np.float32)
    return matrix, original


def fit_models(xgb, args, images, labels, cases):
    rng = np.random.default_rng(SEED)
    native, wider, _ = label_widths(labels)
    rows, starts, labels_at = [], [], []
    for case, image, original, expanded in zip(cases, images, native, wider, strict=True):
        candidates = np.flatnonzero(case[2] <= EDIT_RADIUS)
        where = rng.choice(candidates, size=8500, replace=False)
        matrix, prior = evidence(case, image[0], where)
        rows.append(matrix)
        starts.append(prior)
        labels_at.append(np.stack((original.ravel()[where], expanded.ravel()[where]), axis=1))
    matrix, margin, styles = np.vstack(rows), np.concatenate(starts), np.vstack(labels_at).astype(np.float32)
    params = {'objective': 'reg:logistic', 'eta': 0.075, 'max_depth': 4, 'min_child_weight': 28,
              'subsample': 0.85, 'colsample_bytree': 0.9, 'reg_lambda': 4, 'tree_method': 'hist',
              'nthread': 2, 'seed': SEED}
    models = {}
    for kind, mixture in STYLE_TARGETS.items():
        data = xgb.DMatrix(matrix, label=styles @ np.asarray(mixture, dtype=np.float32), base_margin=margin, nthread=2)
        model = xgb.train(params, data, num_boost_round=110)
        path = args.out / f'{kind}.ubj'
        model.save_model(path)
        models[kind] = model
        print(f'FIT edge_gate model={kind} train_slices={len(images)} pixels={len(matrix)} '
              f'trees=110 sha256={sha256(path)}', flush=True)
    return models


def scored_cases(xgb, model, images, cases):
    for case, image in zip(cases, images, strict=True):
        base, _, distance, _, _ = case
        where = np.flatnonzero(distance <= EDIT_RADIUS)
        matrix, prior = evidence(case, image[0], where)
        data = xgb.DMatrix(matrix, base_margin=prior, nthread=2)
        learned = model.predict(data, output_margin=True)
        if not np.isfinite(learned).all():
            raise ValueError('Nonfinite calibration score')
        inside = base.ravel()[where]
        yield base, where, inside, prior, learned


def ordered_sides(case, blend, addition_penalty=0.0):
    base, where, inside, prior, learned = case
    margin = prior + blend * (learned - prior)
    penalty = np.asarray(addition_penalty, dtype=margin.dtype)
    margin -= np.where(inside, 0.0, penalty)
    additions = np.flatnonzero(~inside)
    removals = np.flatnonzero(inside)
    additions = additions[np.argsort(-margin[additions], kind='stable')]
    removals = removals[np.argsort(margin[removals], kind='stable')]
    count = min(len(additions), len(removals))
    return base, where[additions], where[removals], margin[additions[:count]] - margin[removals[:count]]


def edit(pairs, profile):
    base, add, remove, difference = pairs
    area = int(base.sum())
    trim = round(area * profile['trim'])
    limit = min(len(difference), round(area * profile['cap']), len(remove) - trim)
    count = int(np.count_nonzero(difference[:limit] > profile['margin']))
    result = base.ravel().copy()
    result[add[:count]] = True
    result[remove[:count + trim]] = False
    if result.sum() != area - trim:
        raise ValueError('Calibration violated the prediction area')
    return result.reshape(base.shape)


def select(xgb, args):
    images, labels = read_split(DATA, 'train')
    train, _ = load_cases(args.replay, 'training')
    models = fit_models(xgb, args, images[TRAIN_SLICES], labels[TRAIN_SLICES], train)
    cases, previous = load_cases(args.replay, 'validation')
    widths = label_widths(labels[VALIDATION_SLICES])
    positions = [bands(truth) for truth in widths]
    anchors = [pixel_metrics(previous, truth) for truth in widths]
    previous_near = [near_fp(previous, positions_2px) for positions_2px in positions]
    rows = []
    for kind, model in models.items():
        evidence_maps = list(scored_cases(xgb, model, images[VALIDATION_SLICES], cases))
        for blend in (0.15, 0.35, 0.65, 1.0):
            ordered = [ordered_sides(row, blend) for row in evidence_maps]
            for margin, cap, trim in product((0.0, 0.10, 0.25), (0.025, 0.06, 0.12), (0.0, 0.005, 0.01)):
                profile = {'model': kind, 'blend': blend, 'margin': margin, 'cap': cap, 'trim': trim}
                masks = np.stack([edit(pair, profile) for pair in ordered])
                metrics = [pixel_metrics(masks, truth) for truth in widths]
                delta = [near_fp(masks, zone) - ref for zone, ref in zip(positions, previous_near, strict=True)]
                guard = min(proposed[key] - ref[key] for proposed, ref in zip(metrics[:2], anchors[:2], strict=True)
                            for key in ('precision', 'dice', 'recall'))
                gain = float(np.mean([p['precision'] - t['precision'] for p, t in zip(metrics[:2], anchors[:2], strict=True)]))
                stress = min(metrics[2][key] - anchors[2][key] for key in ('dice', 'recall'))
                eligible = guard >= -1e-12 and max(delta[:2]) <= 0 and min(delta[:2]) < 0
                rows.append({**profile, 'eligible': eligible, 'near_delta': delta, 'guard': guard,
                             'gain': gain, 'wide_quality_change': stress, 'metrics': dict(zip(WIDTHS, metrics, strict=True))})
    viable = [row for row in rows if row['eligible']]
    choices = viable or [row for row in rows if max(row['near_delta'][:2]) <= 0]
    if not choices:
        print('SELECT edge_gate no profile reduced near FP on native and +1 px labels', flush=True)
        write_json(args.out / 'validation.json', {'selected': None, 'profiles': rows})
        return
    best = max(choices, key=lambda row: (row['gain'] if viable else row['guard'], -sum(row['near_delta'][:2])))
    model_path = args.out / f'{best["model"]}.ubj'
    selected = {**best, 'model_sha256': sha256(model_path)}
    print(f'SELECT edge_gate eligible={len(viable)} of {len(rows)} chosen={selected}', flush=True)
    write_json(args.out / 'validation.json', {'selected': selected, 'profiles': rows,
               'train_slices': '1-24', 'validation_slices': '26-30', 'seed': SEED})


def predictor(xgb, args):
    profile = read_json(args.out / 'validation.json')['selected']
    if profile is None:
        return None, None
    model = xgb.Booster(params={'nthread': 2})
    path = args.out / f'{profile["model"]}.ubj'
    if sha256(path) != profile['model_sha256']:
        raise ValueError('Calibrator differs from the validation selection')
    model.load_model(path)
    return model, profile


def predict_masks(xgb, model, profile, images, cases):
    return np.stack([edit(ordered_sides(scored, profile['blend']), profile)
                     for scored in scored_cases(xgb, model, images, cases)])


def test(xgb, args):
    model, profile = predictor(xgb, args)
    if profile is None:
        print('TEST edge_gate skipped: no profile selected', flush=True)
        return
    if args.cohort == 'historical':
        images, labels = read_split(DATA, 'test')
        cases, previous = load_cases(args.replay, 'historical')
    else:
        with np.load(args.replay / f'{args.cohort}_input.npz') as inputs:
            images, labels = inputs['images'], inputs['labels']
        cases, previous = load_cases(args.replay, args.cohort)
    masks = predict_masks(xgb, model, profile, images, cases)
    evaluate_cases(args.cohort, cases, previous, labels, masks, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('select', 'test'))
    parser.add_argument('--cohort', choices=('historical', 'heldout_25', 'gerhard'), default='historical')
    parser.add_argument('--replay', type=Path, default=ROOT / 'decoder_reversal')
    parser.add_argument('--out', type=Path, default=ROOT / 'edge_gate')
    parser.add_argument('--xgb-site', type=Path, help='optional site-packages with XGBoost 3.2')
    args = parser.parse_args()
    if args.xgb_site:
        sys.path.append(str(args.xgb_site))
    import xgboost as xgb

    args.out.mkdir(parents=True, exist_ok=True)
    {'select': select, 'test': test}[args.stage](xgb, args)


if __name__ == '__main__':
    main()
