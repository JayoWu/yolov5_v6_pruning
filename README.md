# YOLOv5 v6 结构化通道剪枝

[English](README.en.md)

这个项目在 YOLOv5 v6 上实现结构化通道剪枝，可生成卷积层更窄的模型，并接入微调、检测和评估流程。项目最初用于叶片目标检测，下面的对比使用公开 COCO 图像验证流程和精度、速度的取舍。

本次复测中，**瓶颈内剪枝＋卷积校正**把 mAP@0.5:0.95 从初测 5% 档的 **36.89%** 恢复到 **41.86%**，剪前基线为 **44.20%**。同轮 CPU 前向中位数降低 **2.4%**，GPU 前向基本持平。

## 数据划分

| 用途 | 来源 | 图片数 |
| --- | --- | ---: |
| 稀疏训练、微调和卷积校正 | COCO128，按文件名排序后以种子 41 打乱，取前 112 张 | 112 |
| 训练过程验证及方案筛选 | COCO128 的其余图像 | 16 |
| 最终精度对比 | COCO val2017，固定的 128 张有标注图像，共 956 个框 | 128 |

训练、开发和最终评估的图片 ID 互不重叠。最终样本 ID、原始测量数据和下载脚本都在仓库内。[COCO128](https://docs.ultralytics.com/datasets/detect/coco128) · [COCO](https://cocodataset.org/#download) · [评估图片 ID](benchmarks/coco-val128-ids.txt) · [实测 CSV](benchmarks/results.csv)

历史叶片目录保留了标签和 [数据配置](medical_plants/data.yaml)。要复现原任务，需要补齐对应图像并指定独立验证集。

## 实测对比

基线为官方 YOLOv5s v6.0 权重经 3 轮稀疏训练后的检查点。精度评估使用 YOLOv5 的 `val.py`，FP32，`imgsz=640`，batch 8，置信度阈值 0.001，NMS IoU 阈值 0.60。测速使用融合卷积和 BN 的模型，固定 `640×640`、batch 1，预热后统计 24 张图的前向耗时中位数。GPU 为 RTX 4070 Laptop FP16，CPU 为双线程 FP32。

### 初次实验

两档全局 BN 剪枝各微调 5 轮。每个耗时箭头从同轮剪前基线指向该档剪后模型。

| 全局候选通道目标 / 各层最低保留 | 参数量 | mAP@0.5 | mAP@0.5:0.95 | GPU ms/张 | CPU ms/张 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% / 90% | 6,994,709 | 58.77% | 36.89% | 37.73 → 35.65 | 307.2 → 295.8 |
| 20% / 65% | 5,976,549 | 17.61% | 6.87% | 36.44 → 34.02 | 311.7 → 292.4 |

### 后续复测

瓶颈内方案保留残差和拼接分支的输出宽度，只裁 C3 瓶颈内部通道，再用训练图拟合下一层卷积。

| 方案 | 参数量 | mAP@0.5 | mAP@0.5:0.95 | GPU ms/张 | CPU ms/张 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 剪前基线 | 7,235,389 | 64.60% | 44.20% | 8.06 | 176.8 |
| 原 5% 掩码，修正日程后微调 16 轮 | 6,994,709 | 48.42% | 27.93% | — | — |
| 瓶颈内剪枝＋校正，目标 12.5% | 6,953,453 | 63.17% | 41.86% | 8.04 | 172.6 |
| 瓶颈内剪枝＋校正，目标 37.5% | 6,417,821 | 57.25% | 36.86% | 7.89 | 163.9 |

瓶颈目标比例只应用于符合条件的内部通道，实际参数分别减少 **3.9%** 和 **11.3%**。较强档 CPU 前向中位数降低 **7.3%**，mAP@0.5:0.95 比剪前低 **7.34 个百分点**。耗时以各表内同轮对照为准。

### 掉点排查

- 在开发集上，原 5% 掩码只屏蔽 BN 缩放系数时，mAP@0.5:0.95 从 **43.93%** 降到 **33.95%**，真正裁切后为 **33.48%**。同时清零被删通道的 BN 缩放和偏置后，稠密屏蔽模型与紧凑模型的检测头输出最大差约为 **1.1×10⁻⁵**。主要损失出现在通道选择阶段。
- 旧训练脚本预热下限为 1,000 个 batch，初测的稀疏训练和微调分别只有 42 和 70 个 batch。现已按配置计算预热步数，并在每轮末尾提交累计梯度。同掩码延长微调的结果见上表。
- 使用相同的保守瓶颈掩码，开发集 mAP@0.5:0.95 在拟合卷积后从 **31.32%** 升到 **42.88%**。

## 用法

已验证环境为 Python 3.10、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.1 和 NumPy 1.26.3。以下命令从仓库根目录执行。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt "numpy==1.26.3" "opencv-python==4.11.0.86" "Pillow<10" "setuptools<81"
```

### 1. 准备公开数据与权重

```sh
python benchmarks/prepare_data.py --output-dir runs/benchmark-data
```

脚本下载 [官方 YOLOv5s v6.0 权重](https://github.com/ultralytics/yolov5/releases/tag/v6.0)、COCO128 压缩包和固定的 COCO val2017 样本。`train.yaml` 用于训练、校正和开发验证，`val.yaml` 用于最终评估。

### 2. 稀疏训练

```sh
python train_sparsity.py --weights runs/benchmark-data/yolov5s-v6.0.pt --model-cfg cfg/yolov5s_v6.cfg --data runs/benchmark-data/train.yaml --hyp runs/benchmark-data/hyp-benchmark.yaml --epochs 3 --imgsz 416 --batch-size 8 --device 0 --workers 0 --noautoanchor -sr --scale 0.001 --prune 1 --project runs/demo --name sparse
```

### 3. 剪枝

保守瓶颈方案使用训练图进行校正。将 `--fraction` 改成 `0.375` 可运行较强档。

```sh
python prune_bottleneck.py --weights runs/demo/sparse/weights/last.pt --cfg cfg/yolov5s_v6.cfg --data runs/benchmark-data/train.yaml --fraction 0.125 --device 0 --output-dir runs/demo/bottleneck
```

也可以运行全局 BN 剪枝，以 BN 缩放系数的绝对值给通道打分，并为残差分支共享掩码。

```sh
python prune_channels.py --weights runs/demo/sparse/weights/last.pt --cfg cfg/yolov5s_v6.cfg --global-percent 0.05 --layer-keep 0.90 --output-dir runs/demo/global
```

两个入口都生成 `pruned.pt`、`pruned.cfg` 和 `pruned_for_finetune.pt`。`pruned.pt` 可直接用于检测和评估。另外两个文件配对用于微调，`--yaml-cfg` 使用与原模型匹配的 YOLOv5 YAML。

```sh
python prune_finetune.py --cfg runs/demo/global/pruned.cfg --weights runs/demo/global/pruned_for_finetune.pt --yaml-cfg models/yolov5s.yaml --data runs/benchmark-data/train.yaml --hyp runs/benchmark-data/hyp-benchmark.yaml --epochs 5 --imgsz 416 --batch-size 8 --device 0 --workers 0 --noautoanchor --project runs/demo --name finetune
```

### 4. 对比和推理

```sh
python benchmarks/compare.py --data runs/benchmark-data/val.yaml --weights runs/demo/sparse/weights/last.pt runs/demo/bottleneck/pruned.pt --names sparse bottleneck --device 0 --output runs/demo/compare.csv
python detect.py --weights runs/demo/bottleneck/pruned.pt --source data/images --imgsz 640 --device 0
```

`compare.py` 同时输出 CSV 和 JSON，后者记录每轮耗时。CPU 环境可使用 `--device cpu`。上述训练命令使用修正后的预热与梯度更新日程，重新训练的指标可能与历史表格不同。

## 来源与许可

基于 [Ultralytics YOLOv5 v6.0](https://github.com/ultralytics/yolov5/releases/tag/v6.0)，全局通道剪枝流程参考 [ZJU-lishuang/yolov5_prune](https://github.com/ZJU-lishuang/yolov5_prune)。项目代码遵循 [GPL-3.0](LICENSE)。
