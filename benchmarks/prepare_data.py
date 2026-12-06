"""Prepare the COCO training, development and held-out splits used in the README."""

import argparse
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import yaml

HERE = Path(__file__).resolve().parent
RELEASES = 'https://github.com/ultralytics/yolov5/releases/download'


def download(path, *urls):
    if path.is_file() and path.stat().st_size:
        return
    partial = path.with_suffix(path.suffix + '.part')
    last_error = None
    for url in urls:
        try:
            with urlopen(url, timeout=40) as response, partial.open('wb') as target:
                shutil.copyfileobj(response, target)
            partial.replace(path)
            return
        except OSError as error:
            last_error = error
    partial.unlink(missing_ok=True)
    raise RuntimeError(f'Download failed: {path.name}') from last_error


def prepare(root, workers):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name, remote in {'yolov5s-v6.0.pt': 'v6.0/yolov5s.pt', 'coco128.zip': 'v1.0/coco128.zip',
                         'coco2017labels.zip': 'v1.0/coco2017labels.zip'}.items():
        download(root / name, f'{RELEASES}/{remote}')

    with ZipFile(root / 'coco128.zip') as archive:
        for name in archive.namelist():
            if re.fullmatch(r'coco128/(?:images/train2017/\d{12}\.jpg|labels/train2017/\d{12}\.txt|LICENSE)', name):
                archive.extract(name, root)
    train = sorted((root / 'coco128/images/train2017').glob('*.jpg'))
    if len(train) != 128:
        raise ValueError(f'Expected 128 COCO128 images, got {len(train)}')
    random.Random(41).shuffle(train)
    for key, paths in [('train', train[:112]), ('dev', train[112:])]:
        (root / f'{key}.txt').write_text(''.join(f'{path.as_posix()}\n' for path in paths), encoding='utf-8')

    ids = (HERE / 'coco-val128-ids.txt').read_text(encoding='utf-8').splitlines()
    if len(ids) != 128 or len(set(ids)) != 128 or any(not re.fullmatch(r'\d{12}', item) for item in ids):
        raise ValueError('Expected 128 unique COCO val2017 image IDs')
    if set(ids).intersection(path.stem for path in train):
        raise ValueError('The held-out images must be disjoint from COCO128')
    images = root / 'coco-val128/images/val2017'
    labels = root / 'coco-val128/labels/val2017'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    with ZipFile(root / 'coco2017labels.zip') as archive:
        for item in ids:
            (labels / f'{item}.txt').write_bytes(archive.read(f'coco/labels/val2017/{item}.txt'))

    def download_image(item):
        name = f'{item}.jpg'
        download(images / name, f'https://images.cocodataset.org/val2017/{name}',
                 f'https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(download_image, ids), 1):
            if count % 32 == 0:
                print(f'COCO val2017: {count}/{len(ids)}', flush=True)

    common = yaml.safe_load((HERE.parent / 'data/coco128.yaml').read_text(encoding='utf-8'))
    for name, val in [('train', 'dev.txt'), ('val', 'coco-val128/images/val2017')]:
        data = dict(path=root.as_posix(), train='train.txt', val=val, nc=common['nc'], names=common['names'])
        (root / f'{name}.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    hyp = yaml.safe_load((HERE.parent / 'data/hyps/hyp.scratch.yaml').read_text(encoding='utf-8'))
    hyp.update(lr0=0.003, lrf=0.2, warmup_epochs=1.0, warmup_bias_lr=0.003, warmup_momentum=0.9, mosaic=0.25)
    (root / 'hyp-benchmark.yaml').write_text(yaml.safe_dump(hyp), encoding='utf-8')
    print(f'{root}: 112 training, 16 development and 128 held-out images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('runs/benchmark-data'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    prepare(args.output_dir, args.workers)
