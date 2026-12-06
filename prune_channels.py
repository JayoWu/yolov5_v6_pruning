"""Compact a YOLOv5 v6 detector using its BatchNorm channel scores."""

import argparse
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from models.experimental import attempt_load
from models.yolo import Detect
from utils.general import increment_path
from utils.model_transfer import copy_weight_v6, copy_weight_v6_reverse, copy_weight_v6x, copy_weight_v6x_reverse
from utils.modelscfg import Darknet, parse_model_cfg
from utils.prune_utils import parse_module_defs2


def channel_indices(model, fraction, layer_keep):
    """Rank eligible channels globally, with one shared mask per residual group."""
    bn_layers, _, eligible, shortcuts, _ = parse_module_defs2(model.module_defs)
    eligible = set(eligible)
    groups = defaultdict(list)
    roots = {}
    for idx in bn_layers:
        roots[idx] = roots[shortcuts[idx]] if idx in shortcuts else idx
        groups[roots[idx]].append(idx)

    scores = {}
    kept = {}
    for root, members in groups.items():
        weights = [model.module_list[idx][1].weight.detach().abs() for idx in members]
        kept[root] = torch.arange(weights[0].numel())
        if fraction and all(idx in eligible for idx in members):
            # Keep channels that are important on either side of a residual addition.
            scores[root] = torch.stack(weights).max(dim=0).values

    if scores:
        global_scores = torch.cat(list(scores.values())).numpy()
        dropped = torch.zeros(len(global_scores), dtype=torch.bool)
        dropped[global_scores.argsort(kind='stable')[:int(len(global_scores) * fraction)]] = True
        offset = 0
        for root, weight in scores.items():
            width = weight.numel()
            retained = width - int(dropped[offset:offset + width].sum())
            count = max(retained, math.ceil(width * layer_keep), 1)
            count = min(width, math.ceil(count / 8) * 8)
            kept[root] = torch.from_numpy((-weight.numpy()).argsort(kind='stable')[:count]).sort().values
            offset += width

    return {idx: kept[root] for idx, root in roots.items()}


def compact_layout(source, kept):
    """Track channel order through routes, residual additions and pooling."""
    definitions = deepcopy(source.module_defs)
    input_width = int(source.hyperparams['channels'])
    previous = (input_width, torch.arange(input_width))
    outputs = []
    convolution_indices = {}
    for idx, (definition, module) in enumerate(zip(definitions, source.module_list)):
        kind = definition['type']
        if kind == 'convolutional':
            width = module[0].out_channels
            channels = kept.get(idx, torch.arange(width))
            convolution_indices[idx] = (previous[1], channels)
            definition['filters'] = str(channels.numel())
            previous = (width, channels)
        elif kind == 'route':
            width = 0
            parts = []
            for reference in map(int, definition['layers'].split(',')):
                part_width, indices = outputs[reference]
                parts.append(indices + width)
                width += part_width
            previous = (width, torch.cat(parts))
        elif kind == 'shortcut' and not torch.equal(previous[1], outputs[int(definition['from'])][1]):
            raise ValueError(f'Incompatible channel masks at shortcut layer {idx}')
        outputs.append(previous)
    return [source.hyperparams.copy(), *definitions], convolution_indices


def copy_pruned_weights(source, compact, indices):
    # A dropped BN scale leaves a constant activation from the BN bias.
    # Fold its convolutional contribution into the next bias or BN mean.
    offset = torch.zeros(int(source.hyperparams['channels']))
    offsets = []
    for idx, definition in enumerate(source.module_defs):
        kind = definition['type']
        if kind == 'convolutional':
            input_indices, output_indices = indices[idx]
            old = source.module_list[idx]
            new = compact.module_list[idx]
            filters = old[0].weight[output_indices]
            # The kernel sum treats the input as constant across the receptive field.
            # At zero-padded borders this is an approximation.
            correction = filters.sum(dim=(2, 3)) @ offset
            new[0].weight.copy_(filters[:, input_indices])
            offset = torch.zeros(old[0].out_channels)
            if old[0].bias is not None:
                new[0].bias.copy_(old[0].bias[output_indices] + correction)
            if int(definition['batch_normalize']):
                new[1].eps = old[1].eps
                new[1].momentum = old[1].momentum
                for name in ('weight', 'bias', 'running_mean', 'running_var'):
                    getattr(new[1], name).copy_(getattr(old[1], name)[output_indices])
                new[1].num_batches_tracked.copy_(old[1].num_batches_tracked)
                new[1].running_mean.sub_(correction)
                offset = old[1].bias.detach().clone()
                if len(old) > 2:
                    offset = old[2](offset)
                offset[output_indices] = 0
        elif kind == 'route':
            offset = torch.cat([offsets[int(ref)] for ref in definition['layers'].split(',')])
        elif kind == 'shortcut':
            offset = offset + offsets[int(definition['from'])]
        offsets.append(offset)


def write_cfg(path, definitions):
    sections = []
    for definition in definitions:
        lines = [f'[{definition["type"]}]']
        for key, value in definition.items():
            if key == 'type':
                continue
            if key == 'anchors':
                value = ', '.join(f'{number:.9g}' for number in value.reshape(-1))
            lines.append(f'{key}={value}')
        sections.append('\n'.join(lines))
    path.write_text('\n\n'.join(sections) + '\n', encoding='utf-8')


@torch.no_grad()
def load_pruning_model(weights, cfg):
    for path in (weights, cfg):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    model = attempt_load(str(weights), map_location='cpu', fuse=False)
    head = model.model[-1]
    if not isinstance(head, Detect) or head.nl not in (3, 4):
        raise ValueError('Expected a YOLOv5 v6 detector with three or four detection heads')
    if any(hasattr(module, 'forward_fuse') and not hasattr(module, 'bn') for module in model.modules()):
        raise ValueError('Use an unfused training checkpoint with BatchNorm layers')

    definitions = parse_model_cfg(str(cfg))
    kinds = {'net', 'convolutional', 'route', 'shortcut', 'maxpool', 'upsample', 'yolo'}
    if any(item['type'] not in kinds or 'groups' in item for item in definitions):
        raise ValueError('Use an ungrouped YOLOv5 v6 cfg from cfg/')
    heads = [idx for idx, item in enumerate(definitions) if item['type'] == 'yolo']
    if len(heads) != head.nl:
        raise ValueError('The cfg and checkpoint have different numbers of detection heads')
    pixel_anchors = (head.anchors * head.stride.reshape(-1, 1, 1)).numpy().reshape(-1, 2)
    for level, idx in enumerate(heads):
        definitions[idx].update(classes=str(head.nc), anchors=pixel_anchors,
                                mask=','.join(str(i) for i in range(level * head.na, (level + 1) * head.na)))
        definitions[idx - 1]['filters'] = str(head.m[level].out_channels)

    source = Darknet(deepcopy(definitions))
    conv_layers = [idx for idx, item in enumerate(source.module_defs) if item['type'] == 'convolutional']
    original_shapes = [source.module_list[idx][0].weight.shape for idx in conv_layers]
    to_cfg, from_cfg = (copy_weight_v6, copy_weight_v6_reverse) if head.nl == 3 else (
        copy_weight_v6x, copy_weight_v6x_reverse)
    try:
        to_cfg(model, source)
        copied_shapes = [source.module_list[idx][0].weight.shape for idx in conv_layers]
    except (AttributeError, IndexError, TypeError) as error:
        raise ValueError('The cfg must match the checkpoint architecture') from error
    if copied_shapes != original_shapes:
        raise ValueError('The cfg must match the checkpoint architecture')
    return model, source, from_cfg


def save_pruned_model(model, compact, definitions, from_cfg, output_dir):
    params_before = sum(param.numel() for param in model.parameters())
    from_cfg(model, compact)
    model.eval()
    params_after = sum(param.numel() for param in model.parameters())

    out = increment_path(Path(output_dir))
    out.mkdir(parents=True)
    write_cfg(out / 'pruned.cfg', definitions)
    anchors = model.model[-1].anchors.detach().clone()
    torch.save({'model': compact.state_dict(), 'anchors': anchors}, out / 'pruned_for_finetune.pt')
    torch.save({'model': deepcopy(model).half()}, out / 'pruned.pt')
    print(f'Parameters: {params_before:,} -> {params_after:,} ({1 - params_after / params_before:.1%} fewer)')
    print(f'Saved pruned.cfg, pruned_for_finetune.pt and pruned.pt to {out}')


@torch.no_grad()
def prune(weights, cfg, output_dir, fraction=0.05, layer_keep=0.90):
    if not 0 <= fraction < 1 or not 0 < layer_keep <= 1:
        raise ValueError('Expected 0 <= --global-percent < 1 and 0 < --layer-keep <= 1')
    model, source, from_cfg = load_pruning_model(weights, cfg)
    definitions, indices = compact_layout(source, channel_indices(source, fraction, layer_keep))
    compact = Darknet(deepcopy(definitions))
    copy_pruned_weights(source, compact, indices)
    save_pruned_model(model, compact, definitions, from_cfg, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='unfused YOLOv5 training checkpoint (.pt)')
    parser.add_argument('--cfg', type=Path, default=Path('cfg/yolov5s_v6.cfg'), help='matching unpruned Darknet cfg')
    parser.add_argument('--global-percent', type=float, default=0.05,
                        help='fraction of eligible channels to remove before alignment')
    parser.add_argument('--layer-keep', type=float, default=0.90, help='minimum retained channel fraction per layer')
    parser.add_argument('--output-dir', type=Path, default=Path('runs/prune/exp'), help='directory for the compact model')
    args = parser.parse_args()
    prune(args.weights, args.cfg, args.output_dir, args.global_percent, args.layer_keep)
