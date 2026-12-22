"""ISBI membrane refinement using centerline and between-cell supervision."""

import argparse
from copy import deepcopy
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from scipy.ndimage import distance_transform_edt, label, shift
from scipy.special import expit

from compare_isbi import sha256, verify_protocol
from evaluate_module_a import load_head, original_geometry, refine
from refine_isbi_high_precision import load_previous, read_json
from refine_isbi_precision import ADJACENCY, load_boundary, orient, rank_mask
from refine_isbi_single_pass import WIDTHS, label_widths
from runs.isbi2012.boundary_ranking.experiment import strict_load
from train import TRAIN_SLICES, VALIDATION_SLICES, read_split, write_json
from vision_model import MembraneLoss, UNet


DATA = Path('data/isbi2012')
PRIOR = Path('runs/isbi2012/matched_control')
SEED = 20261205
HALO = 16
PATCH = 128
BATCH = 3
CHECKPOINTS = (80, 200, 360)
OFFSETS = ((0, 6), (6, 0), (5, 5), (5, -5), (0, 10), (10, 0), (7, 7), (7, -7))
ARMS = ('decoder', 'centerline', 'affinity')


class StructureDecoder(nn.Cell):
    """Share the encoder and deep decoder, keeping the reference output available."""

    def __init__(self, backbone: UNet):
        super().__init__()
        self.backbone = backbone
        self.decoder2 = deepcopy(backbone.decoder2)
        self.decoder1 = deepcopy(backbone.decoder1)
        self.head = deepcopy(backbone.head)
        self.shape = nn.SequentialCell(
            nn.Conv2d(32, 16, 3, pad_mode='same', has_bias=True),
            nn.ReLU(),
        )
        self.center = nn.Conv2d(16, 1, 1, has_bias=True)
        self.crosses = nn.Conv2d(16, len(OFFSETS), 1, has_bias=True)
        for parameter in self.backbone.get_parameters():
            parameter.requires_grad = False
        for _, cell in self.cells_and_names():
            if isinstance(cell, nn.BatchNorm2d):
                cell.use_batch_statistics = False

    def shared_features(self, image):
        net = self.backbone
        a = net.encoder1(image)
        b = net.encoder2(net.pool(a))
        c = net.encoder3(net.pool(b))
        d = net.encoder4(net.pool(c))
        middle = net.decoder4(net.bottleneck(net.pool(d)), d)
        return a, b, net.decoder3(middle, c)

    def new_outputs(self, a, b, deep):
        decoded = self.decoder1(self.decoder2(deep, b), a)
        shape = self.shape(ops.concat((a, decoded), axis=1))
        return self.head(decoded), self.center(shape), self.crosses(shape)

    def construct(self, image):
        a, b, deep = self.shared_features(image)
        old = self.backbone.decoder1(self.backbone.decoder2(deep, b), a)
        return self.backbone.head(old), ops.concat((a, old), axis=1), self.new_outputs(a, b, deep)


class StructureLoss(nn.Cell):
    def __init__(self, model, arm):
        super().__init__()
        self.model = model
        self.centerline = arm != 'decoder'
        self.affinity = arm == 'affinity'
        self.region_loss = MembraneLoss(add_dice=True)
        self.binary = nn.BCEWithLogitsLoss(reduction='none')

    def construct(self, image, targets):
        features = self.model.shared_features(image)
        region, center, crosses = self.model.new_outputs(*features)
        region = region[:, :, HALO:-HALO, HALO:-HALO]
        loss = self.region_loss(region, targets[:, 0:1])
        if self.centerline:
            center = center[:, :, HALO:-HALO, HALO:-HALO]
            truth = targets[:, 1:2]
            loss = loss + 0.5 * ops.mean((1.0 + 3.0 * truth) * self.binary(center, truth))
        if self.affinity:
            crosses = crosses[:, :, HALO:-HALO, HALO:-HALO]
            truth = targets[:, 2:2 + len(OFFSETS)]
            valid = targets[:, 2 + len(OFFSETS):]
            weights = valid * (1.0 + 3.0 * truth)
            loss = loss + 0.5 * ops.sum(weights * self.binary(crosses, truth)) / (ops.sum(weights) + 1e-6)
        return loss


def cell_geometry(truth):
    cells = label(~truth, structure=ADJACENCY)[0]
    nearest_index = distance_transform_edt(truth, return_distances=False, return_indices=True)
    nearest = cells[tuple(nearest_index)]
    center = np.zeros_like(truth)
    for axis in (0, 1):
        left = [slice(None)] * 2
        right = [slice(None)] * 2
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        between = nearest[left] != nearest[right]
        center[left] |= between
        center[right] |= between
    distance = distance_transform_edt(~(center & truth))
    return cells, np.exp(-0.5 * (distance / 1.5) ** 2).astype(np.float32)


def crossing_targets(cells):
    side = cells.shape[0] - 2 * HALO
    targets, valid = [], []
    for dy, dx in OFFSETS:
        start_y, start_x = HALO - dy, HALO - dx
        end_y, end_x = HALO + dy, HALO + dx
        first = cells[start_y:start_y + side, start_x:start_x + side]
        second = cells[end_y:end_y + side, end_x:end_x + side]
        available = (first > 0) & (second > 0)
        targets.append(available & (first != second))
        valid.append(available)
    return np.stack(targets + valid)


def batches(images, truth, geometry):
    rng = np.random.default_rng(SEED)
    size = PATCH + 2 * HALO
    while True:
        examples, targets = [], []
        for index in rng.integers(len(images), size=BATCH):
            top, left = rng.integers(images.shape[-1] - size + 1, size=2)
            turns, flip = int(rng.integers(4)), bool(rng.integers(2))
            window = np.s_[top:top + size, left:left + size]
            cells, center = geometry[index]
            image = orient(images[index, 0][window], turns, flip)
            image = np.clip((image - 0.5) * rng.uniform(0.88, 1.12) + rng.uniform(0.46, 0.54), 0, 1)
            region, proximity = [orient(field[window], turns, flip)[HALO:-HALO, HALO:-HALO]
                                 for field in (truth[index, 0], center)]
            examples.append(image[None])
            targets.append(np.concatenate((np.stack((region, proximity)),
                                           crossing_targets(orient(cells[window], turns, flip)))))
        yield Tensor(np.stack(examples).astype(np.float32)), Tensor(np.stack(targets).astype(np.float32))


class Reference:
    def __init__(self, prior=PRIOR):
        _, self.checkpoint, self.context = load_previous(argparse.Namespace(output_dir=prior))
        self.boundary = load_boundary(prior)
        self.alignment = read_json(prior / 'matched_false_positives/alignment_validation.json')['profiles']['both_widths']
        directory = prior / 'module_a'
        self.profile = read_json(directory / 'validation.json')['profiles']['binary_head']
        self.binary = load_head(directory, self.profile)
        self.binary.set_train(False)

    def geometry(self, image, logits, features):
        shape = original_geometry(image, logits, self.boundary, self.context, self.alignment)
        base = shape[0]
        if not base.any() or base.all():
            # A uniform mask has no interface for area-preserving boundary edits.
            return base, np.where(base, np.float32(1e-6), np.float32(-1e-6)), np.full(base.shape, np.inf)
        weight, radius = self.profile['weight'], self.profile['radius']
        evidence = 2 * expit(self.binary(features).asnumpy()[0, 0]) - 1
        mask = refine(shape, evidence, radius, weight)
        priority = shape[1] + weight * evidence * (shape[2] <= radius)
        cut = (priority[mask].min() + priority[~mask].max()) / 2
        gap = np.where(mask, np.maximum(priority - cut, 1e-6), np.minimum(priority - cut, -1e-6))
        distance = np.maximum(distance_transform_edt(mask), distance_transform_edt(~mask))
        return mask, gap, distance


def infer(model, images, reference, previous=None):
    model.set_train(False)
    results, timings = [], []
    for index, image in enumerate(images):
        start = perf_counter()
        logits, features, (membrane, center, crosses) = model(Tensor(image[None]))
        if previous is None:
            base = reference.geometry(image, logits, features)
        else:
            base = previous[index][0]
        delta = expit(membrane.asnumpy()[0, 0]) - expit(logits.asnumpy()[0, 0])
        delta = shift(delta, reference.alignment['offset_yx'], order=1, mode='nearest', prefilter=False)
        middle = expit(center.asnumpy()[0, 0])
        crossing = expit(crosses.asnumpy()[0]).max(axis=0)
        timings.append(perf_counter() - start)
        results.append((base, delta, middle, crossing))
    return results, timings


def refined_mask(case, profile):
    (base, gap, distance), delta, center, crosses = case
    band = distance <= profile['band']
    priority = gap + profile['region'] * delta + profile['center'] * center + profile['cross'] * crosses
    ranking = (priority.ravel(), np.flatnonzero(band), base & ~band, int(base.sum()))
    result = rank_mask(ranking, 1.0)
    if result.sum() != base.sum() or np.any((result ^ base) & ~band):
        raise ValueError('membrane area or pixels outside the candidate band changed')
    return result


def pixel_metrics(masks, labels):
    prediction = masks if masks.ndim == 3 else masks[:, 0]
    truth = labels[:, 0]
    tp = (prediction & truth).sum(axis=(1, 2))
    area = prediction.sum(axis=(1, 2))
    labelled = truth.sum(axis=(1, 2))
    return {key: float(value.mean()) for key, value in
            (('precision', tp / area), ('dice', 2 * tp / (area + labelled)), ('recall', tp / labelled))}


def profiles(arm):
    centers = (0.0,) if arm == 'decoder' else (0.0, 0.10, 0.25, 0.5)
    crosses = (0.0, 0.10, 0.25) if arm == 'affinity' else (0.0,)
    for band, region, center, cross in product((3, 6), (0.0, 0.35, 0.7, 1.0), centers, crosses):
        if any((region, center, cross)):
            yield {'band': band, 'region': region, 'center': center, 'cross': cross}


def validation_rows(cases, widths, baseline, arm, step):
    for params in profiles(arm):
        masks = np.stack([refined_mask(case, params) for case in cases])
        metrics = [pixel_metrics(masks, truth) for truth in widths]
        change = [{k: row[k] - ref[k] for k in row} for row, ref in zip(metrics, baseline, strict=True)]
        guard = min(delta[key] for delta in change for key in ('dice', 'recall'))
        precision = float(np.mean([delta['precision'] for delta in change[1:]]))
        yield {'step': step, **params, 'guard': guard, 'precision_gain_stress': precision,
               'eligible': guard >= -0.001 and change[0]['precision'] >= -0.001 and precision > 0,
               'metrics': dict(zip(WIDTHS, metrics, strict=True))}


def choose(rows):
    return max(rows, key=lambda row: (row['eligible'],
                                      row['precision_gain_stress'] if row['eligible'] else row['guard']))


def load_trained(model, checkpoint):
    # The loss Cell prefixes parameters with its model attribute during training.
    weights = {name.removeprefix('model.'): value for name, value in ms.load_checkpoint(str(checkpoint)).items()}
    missing, unused = ms.load_param_into_net(model, weights, strict_load=True)
    if missing or unused:
        raise ValueError(f'{checkpoint}: missing={missing}, unused={unused}')
    model.set_train(False)
    return model


def fit(args, reference):
    verify_protocol(argparse.Namespace(data_dir=DATA, output_dir=PRIOR, checkpoint=args.checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    images, labels = read_split(DATA, 'train')
    validation = images[VALIDATION_SLICES]
    widths = label_widths(labels[VALIDATION_SLICES])
    truth = labels[TRAIN_SLICES]
    geometry = [cell_geometry(mask) for mask in truth[:, 0]]
    before, _ = infer(args.model, validation, reference)
    baseline_masks = np.stack([case[0][0] for case in before])
    baseline = [pixel_metrics(baseline_masks, target) for target in widths]
    print(f'DATA training={len(truth)} validation={len(validation)} device={args.device} seed={SEED} arm={args.arm}', flush=True)
    print(f'INIT decoder_max_delta={max(float(np.abs(case[1]).max()) for case in before):.9f}', flush=True)
    if any(np.any(case[1]) for case in before):
        raise ValueError('Reference and trainable decoder predictions differ at initialization')
    loss = StructureLoss(args.model, args.arm)
    step_train = nn.TrainOneStepCell(loss, nn.Adam(loss.trainable_params(), learning_rate=0.00015))
    stream = batches(images[TRAIN_SLICES], truth, geometry)
    step_train.set_train()
    snapshots, rows, losses = {}, [], []
    started = perf_counter()
    for step in range(1, CHECKPOINTS[-1] + 1):
        value = float(step_train(*next(stream)).asnumpy())
        if not np.isfinite(value):
            raise ValueError(f'Nonfinite loss at step {step}')
        losses.append(value)
        if step in CHECKPOINTS:
            name = args.out / f'{args.arm}_{step:03}.ckpt'
            ms.save_checkpoint(args.model, str(name))
            snapshots[step] = {'checkpoint': name.name, 'sha256': sha256(name)}
            cases, _ = infer(args.model, validation, reference, before)
            trial = list(validation_rows(cases, widths, baseline, args.arm, step))
            best = choose(trial)
            rows.extend(trial)
            print(f'VAL {args.arm} step={step} loss={np.mean(losses[-20:]):.5f} '
                  f'gain_stress_pp={100 * best["precision_gain_stress"]:+.4f} '
                  f'guard_pp={100 * best["guard"]:+.4f} eligible={sum(r["eligible"] for r in trial)} '
                  f'seconds={perf_counter()-started:.1f}', flush=True)
            args.model.set_train()
    selected = choose(rows)
    region_only = choose([row for row in rows if row['center'] == row['cross'] == 0])
    write_json(args.out / f'{args.arm}_validation.json', {
        'arm': args.arm, 'training_slices': '1-24', 'validation_slices': '26-30',
        'equal_area': True, 'seed': SEED, 'reference': baseline, 'evaluated_profiles': len(rows),
        'selected': {**selected, **snapshots[selected['step']]},
        'without_structure_at_inference': {**region_only, **snapshots[region_only['step']]},
    })
    print(f'SELECT {args.arm} step={selected["step"]} band={selected["band"]} region={selected["region"]} '
          f'center={selected["center"]} cross={selected["cross"]} eligible={selected["eligible"]}', flush=True)


def details(name, masks, targets, incumbent):
    result = []
    for index, (mask, truth, base) in enumerate(zip(masks, targets[:, 0], incumbent, strict=True), 1):
        fp = mask & ~truth
        added, removed = mask & ~base, base & ~mask
        distance = distance_transform_edt(~truth)
        result.append({'method': name, 'slice': index, **pixel_metrics(mask[None], truth[None, None]),
                       'predicted_pixels': int(mask.sum()), 'false_positive': int(fp.sum()),
                       'near_fp': int((fp & (distance <= 2)).sum()),
                       'mid_fp': int((fp & (distance > 2) & (distance <= 4)).sum()),
                       'far_fp': int((fp & (distance > 4)).sum()),
                       'swaps': int(added.sum()), 'added_true': int((added & truth).sum()),
                       'removed_true': int((removed & truth).sum())})
    return result


def test(args, reference):
    verify_protocol(argparse.Namespace(data_dir=DATA, output_dir=PRIOR, checkpoint=args.checkpoint))
    names = (*ARMS, 'distilled') if args.with_distilled else ARMS
    reports = {name: read_json(args.out / f'{name}_validation.json')['selected'] for name in names}
    images, truth = read_split(DATA, 'test')
    incumbent, rows, metrics, times = None, [], {}, {}
    prior = read_json(PRIOR / 'module_a/test.json')
    for name, profile in reports.items():
        checkpoint = args.out / profile['checkpoint']
        if sha256(checkpoint) != profile['sha256']:
            raise ValueError(f'{name}: checkpoint different from validation selection')
        load_trained(args.model, checkpoint)
        cases, seconds = infer(args.model, images, reference)
        base = np.stack([case[0][0] for case in cases])
        if incumbent is None:
            incumbent = base
            metrics['incumbent'] = pixel_metrics(incumbent, truth)
            expected = prior['metrics']['binary_head']
            if any(abs(value - expected[key]) > 1e-12 for key, value in metrics['incumbent'].items()):
                raise ValueError('Current predictions do not reproduce the reference report')
            rows.extend(details('incumbent', incumbent, truth, incumbent))
        elif not np.array_equal(base, incumbent):
            raise ValueError(f'{name}: frozen reference predictions changed')
        masks = []
        for index, case in enumerate(cases):
            started = perf_counter()
            masks.append(refined_mask(case, profile))
            seconds[index] += perf_counter() - started
        masks = np.stack(masks)
        metrics[name] = pixel_metrics(masks, truth)
        rows.extend(details(name, masks, truth, incumbent))
        times[name] = float(np.median(seconds[1:]) * 1000)
    totals = {}
    for name, result in metrics.items():
        samples = [row for row in rows if row['method'] == name]
        totals[name] = {key: sum(row[key] for row in samples) for key in
                        ('near_fp', 'mid_fp', 'far_fp', 'false_positive', 'swaps', 'added_true', 'removed_true')}
        if totals[name]['added_true'] - totals[name]['removed_true'] != totals['incumbent']['false_positive'] - totals[name]['false_positive']:
            raise ValueError('Fixed-area corrections do not balance against false positives')
        print(f'TEST {name} slices={len(samples)} P={result["precision"]:.8f} D={result["dice"]:.8f} '
              f'R={result["recall"]:.8f} near_fp={totals[name]["near_fp"]} '
              f'net_true={totals[name]["added_true"] - totals[name]["removed_true"]:+d}', flush=True)
    with (args.out / 'per_slice.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gate = {name: result['precision'] > prior['open_unet_precision']
            and all(result[key] >= metrics['incumbent'][key] for key in ('dice', 'recall'))
            and totals[name]['near_fp'] < totals['incumbent']['near_fp']
            for name, result in metrics.items() if name != 'incumbent'}
    write_json(args.out / 'test.json', {'shared_trunk_passes': 1, 'slices': len(truth), 'same_area': True,
              'frozen_reference_reproduced': True, 'profiles': reports, 'metrics': metrics,
              'counts': totals, 'median_model_and_postprocess_ms': times, 'target_met': gate})
    print(f'CHECK frozen_reference=true exact_area=true shared_trunk_passes=1 target_met={gate}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'test'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--with-distilled', action='store_true', help='include the validation-selected D4 student')
    parser.add_argument('--device', choices=('CPU', 'Ascend'), default='CPU')
    parser.add_argument('--out', type=Path, default=Path('runs/isbi2012/boundary_ranking/structure'))
    args = parser.parse_args()
    if args.stage == 'fit' and args.arm is None:
        parser.error('fit requires --arm')
    args.checkpoint = Path('runs/isbi2012/modelarts/bce_dice/best.ckpt')
    ms.set_device(args.device)
    ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_seed(SEED)
    reference = Reference()
    model = strict_load(UNet(), reference.checkpoint)
    args.model = StructureDecoder(model)
    {'fit': fit, 'test': test}[args.stage](args, reference)


if __name__ == '__main__':
    main()
