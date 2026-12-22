"""Import public ISBI, Gerhard, CREMI and U-RISC images into the demo library."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'data/demo-datasets'
SOURCES = ROOT / 'data/demo-dataset-sources'
SIZE = 512
GERHARD_COMMIT = '4a5f051466d24d8dc1e855ab55658bb1b1dcd6bf'
GERHARD_SHA = 'b5b4698e597fc4ed87642b1af3aa57da45f464560a839796a52e23c82d9ebd96'


def center_crop(image):
    width, height = image.size
    if min(width, height) < SIZE:
        raise ValueError(f'Image size {width} × {height} is smaller than {SIZE} × {SIZE}')
    x, y = (width - SIZE) // 2, (height - SIZE) // 2
    return image.crop((x, y, x + SIZE, y + SIZE)).convert('L')


def write_volume(output, dataset, key, name, label_type, frames):
    destination = output / dataset / key
    destination.mkdir(parents=True, exist_ok=True)
    route = f'/api/dataset-images/{dataset}/{key}'
    records = []
    for index, (frame_name, raw, mask) in enumerate(frames, 1):
        filename = f'{index:03d}.png'
        center_crop(raw).save(destination / filename)
        record = {'name': frame_name, 'image': f'{route}/{filename}'}
        if mask is not None:
            if mask.size != raw.size:
                raise ValueError(f'Membrane annotation shape mismatch for {dataset}/{key}/{frame_name}')
            filename = f'{index:03d}-mask.png'
            center_crop(mask).save(destination / filename)
            record['mask'] = f'{route}/{filename}'
        records.append(record)
    if not records:
        raise ValueError(f'No images in {dataset}/{key}')
    print(f'IMPORTED {dataset}/{key} slices={len(records)} membrane_masks={sum("mask" in r for r in records)} '
          f'labels={label_type}', flush=True)
    return {'name': name, 'annotation': label_type, 'slices': records}


def tiff_pairs(split, indices):
    directory = ROOT / 'data/isbi2012'
    with Image.open(directory / f'{split}-volume.tif') as image, Image.open(directory / f'{split}-labels.tif') as mask:
        if image.n_frames != 30 or image.n_frames != mask.n_frames:
            raise ValueError(f'Unexpected ISBI {split} stack size')
        for index in indices:
            image.seek(index)
            mask.seek(index)
            yield f'切片 {index + 1:02d}', image, ImageOps.invert(mask.convert('L'))


def import_isbi(output, _):
    dataset = 'isbi2012'
    volumes = [write_volume(output, dataset, 'test', '官方测试卷', '二值膜标注', tiff_pairs('test', range(30))),
               write_volume(output, dataset, 'held-out', '训练卷留出的第 25 张', '二值膜标注', tiff_pairs('train', (24,)))]
    return {'id': dataset, 'name': 'ISBI 2012', 'volumes': volumes}


def gerhard_pairs(archive, stack):
    prefix = f'groundtruth-drosophila-vnc-{GERHARD_COMMIT}/{stack}'
    for index in range(20):
        with Image.open(BytesIO(archive.read(f'{prefix}/raw/{index:02d}.tif'))) as image:
            mask = None
            if stack == 'stack1':
                with Image.open(BytesIO(archive.read(f'{prefix}/membranes/{index:02d}.png'))) as source:
                    mask = source.convert('L')
            yield f'切片 {index:02d}', image, mask


def import_gerhard(output, _):
    path = ROOT / 'data/isbi-independent/gerhard-4a5f051.zip'
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != GERHARD_SHA:
            raise ValueError('Gerhard source archive differs from the verified release')
    with ZipFile(path) as archive:
        volumes = [write_volume(output, 'gerhard', stack, name, annotation, gerhard_pairs(archive, stack))
                   for stack, name, annotation in (('stack1', 'Stack 1', '二值膜标注'), ('stack2', 'Stack 2', '原图'))]
    return {'id': 'gerhard', 'name': 'Gerhard', 'volumes': volumes}


def import_cremi(output, sources):
    from h5py import File

    volumes = []
    for letter in 'ABC':
        for testing in (False, True):
            code = letter + '+' if testing else letter
            key = f'{letter.lower()}-plus' if testing else letter.lower()
            date = '20160601' if testing else '20160501'
            path = sources / 'cremi' / f'sample_{code}_{date}.hdf'
            with File(path) as volume:
                raw = volume['volumes/raw']
                labels = volume.get('volumes/labels/neuron_ids')
                if raw.ndim != 3 or raw.dtype.name != 'uint8' or (labels is not None and labels.shape != raw.shape):
                    raise ValueError(f'Unexpected CREMI data layout in {path.name}')
                annotation = '神经元实例标签' if labels is not None else '原图'
                name = f'{code}（官方{"测试" if testing else "训练"}卷）'
                frames = ((f'切片 {index + 1:03d}', Image.fromarray(raw[index]), None) for index in range(raw.shape[0]))
                volumes.append(write_volume(output, 'cremi', key, name, annotation, frames))
    return {'id': 'cremi', 'name': 'CREMI', 'volumes': volumes}


def image_files(directory):
    return sorted(path for path in directory.rglob('*') if path.suffix.lower() in {'.png', '.tif', '.tiff', '.jpg', '.jpeg'})


def urisc_labels(directory):
    return {path.stem.rstrip().removesuffix('_m'): path for path in image_files(directory)}


def urisc_pairs(paths, labels):
    for path in paths:
        with Image.open(path) as image:
            size = image.size
            raw = center_crop(image)
        target = None
        label = labels.get(path.stem)
        if label is not None:
            with Image.open(label) as mask:
                # Seven original-scale pairs have the same orientation and center
                # crop origin despite a one-pixel difference in each dimension.
                if mask.size == size or (sorted(size) == [9958, 9959] and mask.size == size[::-1]):
                    target = center_crop(mask)
        yield path.stem, raw, target


def import_urisc(output, sources):
    root = sources / 'u-risc' / 'U-RISC-DATA'
    volumes = []
    tracks = (('track1', 'Track 1', 'Track1'), ('track2', 'Track 2', 'Track2'),
              ('track2-original', 'Track 2 原尺寸', 'Track2_original_size'))
    splits = (('test', '官方测试'), ('train', '官方训练'), ('val', '官方验证'))
    for key, name, folder in tracks:
        for split, label in splits:
            images = image_files(root / 'imgs' / folder / split)
            if not images:
                continue
            labels = urisc_labels(root / 'label' / folder / split)
            volumes.append(write_volume(output, 'u-risc', f'{key}-{split}', f'{name} · {label}',
                                        '原图与可匹配膜标注', urisc_pairs(images, labels)))
    if not volumes:
        raise FileNotFoundError(f'U-RISC source has no images in {root / "imgs"}')
    return {'id': 'u-risc', 'name': 'U-RISC', 'volumes': volumes}


IMPORTERS = {'isbi2012': import_isbi, 'gerhard': import_gerhard, 'cremi': import_cremi, 'u-risc': import_urisc}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=tuple(IMPORTERS))
    parser.add_argument('--sources', type=Path, default=SOURCES)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = args.out / 'catalog.json'
    existing = json.loads(catalog.read_text(encoding='utf-8'))['datasets'] if catalog.is_file() else []
    by_id = {entry['id']: entry for entry in existing}
    for dataset in args.datasets:
        by_id[dataset] = IMPORTERS[dataset](args.out, args.sources)
        pending = catalog.with_suffix('.pending')
        pending.write_text(json.dumps({'datasets': [by_id[key] for key in IMPORTERS if key in by_id]},
                                      ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        pending.replace(catalog)


if __name__ == '__main__':
    main()
