"""Compare detection AP and warmed-up forward latency on the same images."""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import val
from models.experimental import attempt_load
from utils.augmentations import letterbox
from utils.datasets import create_dataloader
from utils.general import check_dataset, set_logging
from utils.torch_utils import select_device


def measure(models, images, device, rounds):
    trials = {name: [] for name in models}
    names = list(models)
    with torch.inference_mode():
        for model in models.values():
            for image in images[:16]:
                model(image)
        for trial in range(rounds):
            offset = trial % len(names)
            order = names[offset:] + names[:offset]
            if (trial // len(names)) % 2:
                order.reverse()
            for name in order:
                model = models[name]
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for image in images:
                        prediction = model(image)[0]
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                else:
                    start = time.perf_counter()
                    for image in images:
                        prediction = model(image)[0]
                    elapsed = (time.perf_counter() - start) * 1000
                if not torch.isfinite(prediction).all().item():
                    raise ValueError(f'Non-finite predictions from {name}')
                trials[name].append(elapsed / len(images))
    return trials


def compare(args):
    if len(args.names) != len(args.weights) or len(set(args.names)) != len(args.names):
        raise ValueError('Provide one unique --names entry per checkpoint in --weights')
    if args.latency_images < 1:
        raise ValueError('--latency-images must be positive')
    for path in args.weights:
        if not path.is_file():
            raise FileNotFoundError(path)

    set_logging()
    torch.set_num_threads(2)
    device = select_device(args.device, batch_size=8)
    dataset = check_dataset(args.data, autodownload=False)
    dataloader, images = create_dataloader(dataset['val'], 640, 8, 32, rect=True, pad=0.5, workers=0)
    checkpoints = dict(zip(args.names, args.weights))
    results = {}
    for name, checkpoint in checkpoints.items():
        print(f'\n[{name}] {checkpoint}', flush=True)
        model = attempt_load(str(checkpoint), map_location=device, fuse=False)
        row = dict(parameters=sum(p.numel() for p in model.parameters()), checkpoint_bytes=checkpoint.stat().st_size)
        result, _, _ = val.run(dataset, model=model.fuse().eval(), dataloader=dataloader,
                               imgsz=640, batch_size=8, half=False, plots=False, conf_thres=0.001, iou_thres=0.6)
        row.update(zip(('precision', 'recall', 'map50', 'map50_95'), map(float, result[:4])))
        results[name] = row
        del model

    inputs = []
    for path in sorted(images.img_files)[:args.latency_images]:
        frame = letterbox(cv2.imread(path), (640, 640), auto=False, stride=32)[0]
        rgb = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1))
        inputs.append(torch.from_numpy(rgb).unsqueeze(0).float() / 255)

    setups = [('cpu_fp32', torch.device('cpu'), torch.float32, 3)]
    if device.type == 'cuda':
        setups.insert(0, ('cuda_fp16', device, torch.float16, 5))
    timing = {}
    for label, target, dtype, rounds in setups:
        models = {name: attempt_load(str(path), map_location=target).to(dtype=dtype) for name, path in checkpoints.items()}
        trials = measure(models, [frame.to(device=target, dtype=dtype) for frame in inputs], target, rounds)
        timing[label] = trials
        for name, speeds in trials.items():
            results[name][f'{label}_ms'] = statistics.median(speeds)
        del models

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', *next(iter(results.values()))])
        writer.writeheader()
        for name, row in results.items():
            writer.writerow(dict(model=name, **row))
    summary = dict(images=len(images), boxes=sum(len(label) for label in images.labels), latency_images=len(inputs),
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   torch=torch.__version__, latency_trials_ms=timing, models=results)
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Saved comparison to {args.output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, nargs='+', required=True)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--device', default='')
    parser.add_argument('--latency-images', type=int, default=24)
    parser.add_argument('--output', type=Path, default=Path('runs/benchmark-results.csv'))
    compare(parser.parse_args())
