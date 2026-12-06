"""Prune C3 bottleneck hidden channels and fit the next convolution on training data."""

import argparse
import math
from copy import deepcopy
from pathlib import Path

import torch

from models.common import Bottleneck
from prune_channels import compact_layout, copy_pruned_weights, load_pruning_model, save_pruned_model
from utils.datasets import create_dataloader
from utils.general import check_dataset, check_img_size, set_logging
from utils.modelscfg import Darknet
from utils.torch_utils import select_device


def activation_moments(model, graph, layers, loader, device):
    moments = {}

    def collect(layer, features):
        spatial = features.flatten(2)
        sites = torch.linspace(0, spatial.shape[-1] - 1, min(64, spatial.shape[-1]), device=device).long()
        samples = spatial.index_select(2, sites).transpose(1, 2).reshape(-1, features.size(1)).float()
        width = samples.size(1)
        if layer not in moments:
            moments[layer] = [0, samples.new_zeros(width), samples.new_zeros(width, width)]
        count, total, gram = moments[layer]
        total.add_(samples.sum(dim=0))
        gram.addmm_(samples.T, samples)
        moments[layer][0] = count + samples.size(0)

    model.to(device).eval()
    hooks = [graph.module_list[idx][0].register_forward_pre_hook(
        lambda _, inputs, idx=idx: collect(idx, inputs[0])) for idx in layers]
    try:
        for images, *_ in loader:
            model(images.to(device).float() / 255)
    finally:
        for hook in hooks:
            hook.remove()
        model.cpu()

    statistics = {}
    for idx, (count, total, gram) in moments.items():
        mean = total.cpu() / count
        statistics[idx] = mean, gram.cpu() / count - mean[:, None] * mean
    return statistics


def select_hidden_channels(graph, hidden, statistics, fraction):
    kept = {}
    for first, second in hidden.items():
        _, covariance = statistics[second]
        width = covariance.shape[0]
        if width < 32:
            continue
        drop = math.floor(width * fraction / 8) * 8
        if width <= 64:
            drop = min(drop, 8)
        if not drop:
            continue

        # Score the residual variance of each channel after accounting for the other channels.
        deviation = covariance.diagonal().clamp_min(1e-6).sqrt()
        correlation = covariance / (deviation[:, None] * deviation)
        correlation.diagonal().add_(0.015)
        residual = deviation.square() / torch.linalg.inv(correlation).diagonal().clamp_min(1e-6)
        conv, bn = graph.module_list[second][:2]
        scale = bn.weight.square() / (bn.running_var + bn.eps)
        score = residual * (conv.weight.square().sum(dim=(2, 3)) * scale[:, None]).sum(dim=0)
        kept[first] = score.argsort(stable=True, descending=True)[:width - drop].sort().values
    return kept


def fit_following_convolutions(source, compact, indices, statistics):
    for idx, (inputs, outputs) in indices.items():
        old = source.module_list[idx]
        if inputs.numel() == old[0].in_channels:
            continue
        new = compact.module_list[idx]
        omitted = torch.ones(old[0].in_channels, dtype=torch.bool)
        omitted[inputs] = False
        dropped = omitted.nonzero().flatten()
        mean, covariance = statistics[idx]
        cov = covariance[inputs][:, inputs]
        deviation = cov.diagonal().clamp_min(1e-6).sqrt()
        correlation = cov / (deviation[:, None] * deviation)
        correlation.diagonal().add_(0.02)
        coeff = torch.linalg.solve(correlation, covariance[inputs][:, dropped] / deviation[:, None])
        coeff /= deviation[:, None]
        intercept = mean[dropped] - mean[inputs] @ coeff
        removed = old[0].weight[outputs][:, dropped]
        new[0].weight.add_(torch.einsum('odhw,kd->okhw', removed, coeff))
        # A constant offset is approximated by the kernel sum at padded borders.
        correction = removed.sum(dim=(2, 3)) @ intercept
        new[1].running_mean.copy_(old[1].running_mean[outputs] - correction)


@torch.no_grad()
def run(weights, cfg, data, output_dir, fraction, imgsz, batch_size, device):
    if not 0 <= fraction < 1:
        raise ValueError('Expected 0 <= --fraction < 1')
    set_logging()
    device = select_device(device, batch_size=batch_size)
    model, graph, from_cfg = load_pruning_model(weights, cfg)
    convolutions = {id(layer[0]): idx for idx, layer in enumerate(graph.module_list)
                    if graph.module_defs[idx]['type'] == 'convolutional'}
    hidden = {convolutions[id(layer.cv1.conv)]: convolutions[id(layer.cv2.conv)]
              for layer in model.modules() if isinstance(layer, Bottleneck)}
    if not hidden or any(second != first + 1 for first, second in hidden.items()):
        raise ValueError('Expected consecutive YOLOv5 C3 bottleneck convolutions')

    dataset = check_dataset(data, autodownload=False)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)
    loader, _ = create_dataloader(dataset['train'], imgsz, batch_size, stride, rect=True, pad=0.5, workers=0)
    statistics = activation_moments(model, graph, hidden.values(), loader, device)
    kept = select_hidden_channels(graph, hidden, statistics, fraction)
    definitions, indices = compact_layout(graph, kept)
    compact = Darknet(deepcopy(definitions))
    copy_pruned_weights(graph, compact, indices)
    fit_following_convolutions(graph, compact, indices, statistics)
    save_pruned_model(model, compact, definitions, from_cfg, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='unfused YOLOv5 training checkpoint')
    parser.add_argument('--cfg', type=Path, default=Path('cfg/yolov5s_v6.cfg'), help='matching unpruned Darknet cfg')
    parser.add_argument('--data', type=Path, required=True, help='dataset YAML, using the train split for calibration')
    parser.add_argument('--output-dir', type=Path, default=Path('runs/prune/bottleneck'))
    parser.add_argument('--fraction', type=float, default=0.125, help='target fraction of eligible bottleneck hidden channels')
    parser.add_argument('--imgsz', type=int, default=416)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='', help='CUDA device index or cpu')
    run(**vars(parser.parse_args()))
