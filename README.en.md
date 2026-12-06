# YOLOv5 v6 structured channel pruning

[简体中文](README.md)

This project adds structured channel pruning to YOLOv5 v6. It produces models with narrower convolutions and supports fine-tuning, detection and evaluation. The original application was leaf detection. The experiments below use public COCO images to measure the accuracy and latency trade-off.

**Pruning internal bottleneck channels and refitting the following convolutions** recovered mAP@0.5:0.95 from **36.89%** in the initial 5% run to **41.86%**. The dense baseline scored **44.20%**. In the paired retest, median CPU forward latency fell **2.4%**, while GPU latency was essentially unchanged.

## Data splits

| Use | Source | Images |
| --- | --- | ---: |
| Sparsity training, fine-tuning and convolution calibration | COCO128 sorted by filename, shuffled with seed 41, first 112 images | 112 |
| Development validation and model selection | Remaining COCO128 images | 16 |
| Final accuracy comparison | Fixed annotated COCO val2017 subset with 956 boxes | 128 |

The three splits have disjoint image IDs. The repository tracks the held-out IDs, measurements and data preparation script. [COCO128](https://docs.ultralytics.com/datasets/detect/coco128) · [COCO](https://cocodataset.org/#download) · [Held-out image IDs](benchmarks/coco-val128-ids.txt) · [Measurement CSV](benchmarks/results.csv)

The historical plant directory contains labels and a [dataset configuration](medical_plants/data.yaml). Reproducing that experiment requires the corresponding images and a separate validation split.

## Measured results

The dense baseline is the official YOLOv5s v6.0 checkpoint after three epochs of sparsity training. Accuracy was measured with YOLOv5 `val.py` in FP32 at `imgsz=640`, batch size 8, confidence threshold 0.001 and NMS IoU threshold 0.60. Timing used models with fused convolution and BN, a fixed `640×640` input and batch size 1. The table reports median warmed-up forward latency over 24 images. The GPU was an RTX 4070 Laptop GPU in FP16. CPU timing used FP32 with two threads.

### Initial experiment

Each global BN pruning setting was fine-tuned for five epochs. Each latency arrow starts at its dense baseline measured in the same session.

| Global target / minimum channels retained per layer | Parameters | mAP@0.5 | mAP@0.5:0.95 | GPU ms/image | CPU ms/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% / 90% | 6,994,709 | 58.77% | 36.89% | 37.73 → 35.65 | 307.2 → 295.8 |
| 20% / 65% | 5,976,549 | 17.61% | 6.87% | 36.44 → 34.02 | 311.7 → 292.4 |

### Recovery experiment

The bottleneck method preserves the output widths of residual and concatenation branches. It prunes hidden channels inside C3 bottlenecks and fits the following convolution on training images.

| Model | Parameters | mAP@0.5 | mAP@0.5:0.95 | GPU ms/image | CPU ms/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense baseline | 7,235,389 | 64.60% | 44.20% | 8.06 | 176.8 |
| Original 5% mask, 16 epochs with the corrected schedule | 6,994,709 | 48.42% | 27.93% | — | — |
| Bottleneck pruning and calibration, 12.5% target | 6,953,453 | 63.17% | 41.86% | 8.04 | 172.6 |
| Bottleneck pruning and calibration, 37.5% target | 6,417,821 | 57.25% | 36.86% | 7.89 | 163.9 |

Bottleneck targets apply to eligible hidden channels. Total parameter count fell **3.9%** and **11.3%**, respectively. The larger cut lowered median CPU forward latency by **7.3%** and reduced mAP@0.5:0.95 by **7.34 percentage points**. Compare latency with the baseline from the same table.

### Accuracy diagnosis

- On the development split, applying the original 5% mask only to BN scales reduced mAP@0.5:0.95 from **43.93%** to **33.95%**. The physically compacted model scored **33.48%**. With both BN scales and biases zeroed for dropped channels, dense masking and compaction agreed within roughly **1.1×10⁻⁵** in detection-head output. Most of the accuracy loss occurred during channel selection.
- The old schedule required at least 1,000 warm-up batches. The initial sparsity and fine-tuning runs had only 42 and 70 batches. The corrected schedule uses the configured warm-up length and applies accumulated gradients at the end of each epoch. The results above show what happened when fine-tuning was extended with the same mask.
- With the same conservative bottleneck mask, fitting the following convolutions raised development mAP@0.5:0.95 from **31.32%** to **42.88%**.

## Usage

The tested environment used Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, CUDA 12.1 and NumPy 1.26.3. Run the commands from the repository root. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251)

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt "numpy==1.26.3" "opencv-python==4.11.0.86" "Pillow<10" "setuptools<81"
```

### 1. Prepare public data and weights

```sh
python benchmarks/prepare_data.py --output-dir runs/benchmark-data
```

This downloads the [official YOLOv5s v6.0 checkpoint](https://github.com/ultralytics/yolov5/releases/tag/v6.0), COCO128 and the fixed COCO val2017 sample. Use `train.yaml` for training, calibration and development validation, and `val.yaml` for final evaluation.

### 2. Train for sparsity

```sh
python train_sparsity.py --weights runs/benchmark-data/yolov5s-v6.0.pt --model-cfg cfg/yolov5s_v6.cfg --data runs/benchmark-data/train.yaml --hyp runs/benchmark-data/hyp-benchmark.yaml --epochs 3 --imgsz 416 --batch-size 8 --device 0 --workers 0 --noautoanchor -sr --scale 0.001 --prune 1 --project runs/demo --name sparse
```

### 3. Prune

The conservative bottleneck method calibrates on training images. Use `--fraction 0.375` for the larger cut.

```sh
python prune_bottleneck.py --weights runs/demo/sparse/weights/last.pt --cfg cfg/yolov5s_v6.cfg --data runs/benchmark-data/train.yaml --fraction 0.125 --device 0 --output-dir runs/demo/bottleneck
```

The global BN method ranks channels by the magnitude of their BN scales and shares masks across residual additions.

```sh
python prune_channels.py --weights runs/demo/sparse/weights/last.pt --cfg cfg/yolov5s_v6.cfg --global-percent 0.05 --layer-keep 0.90 --output-dir runs/demo/global
```

Both scripts produce `pruned.pt`, `pruned.cfg` and `pruned_for_finetune.pt`. Use `pruned.pt` for detection and evaluation. Fine-tuning uses the other two files together, along with the YOLOv5 YAML for the original architecture.

```sh
python prune_finetune.py --cfg runs/demo/global/pruned.cfg --weights runs/demo/global/pruned_for_finetune.pt --yaml-cfg models/yolov5s.yaml --data runs/benchmark-data/train.yaml --hyp runs/benchmark-data/hyp-benchmark.yaml --epochs 5 --imgsz 416 --batch-size 8 --device 0 --workers 0 --noautoanchor --project runs/demo --name finetune
```

### 4. Compare models and run detection

```sh
python benchmarks/compare.py --data runs/benchmark-data/val.yaml --weights runs/demo/sparse/weights/last.pt runs/demo/bottleneck/pruned.pt --names sparse bottleneck --device 0 --output runs/demo/compare.csv
python detect.py --weights runs/demo/bottleneck/pruned.pt --source data/images --imgsz 640 --device 0
```

`compare.py` writes CSV and JSON, including individual timing trials in the JSON. Use `--device cpu` on CPU-only systems. The training commands above use the corrected warm-up and optimizer schedule, so newly trained checkpoints may differ from the recorded experiments.

## Credits and license

Based on [Ultralytics YOLOv5 v6.0](https://github.com/ultralytics/yolov5/releases/tag/v6.0). The global channel pruning workflow follows [ZJU-lishuang/yolov5_prune](https://github.com/ZJU-lishuang/yolov5_prune). The project code is licensed under [GPL-3.0](LICENSE).
