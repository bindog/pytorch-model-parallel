[English](README_EN.md)

# 按类别切分分类器与交叉熵

人脸识别和行人 re-ID 常把每个身份当作一个类别来训练特征提取网络。类别到百万、千万级时，普通数据并行（DDP）需要每卡存下整层分类头（FC），只切 FC 权重再把得分矩阵（logits）拼回 0 号卡又会让得分矩阵占用的显存集中在 0 号卡。

这里用 PyTorch 原生的 `torchrun`、`DDP` 和混合精度，把 FC 和交叉熵按类别分摊到各卡，跨卡只需交换每张图的几个统计量即可算交叉熵，并支持 Partial FC 负类抽样，无需 Apex。

## 先在 CPU 上跑起来

只需安装 [PyTorch](https://pytorch.org/get-started/locally/)，不用数据、显卡或 `torchvision`。不传 `--data-path` 时，[train.py](train.py) 会用随机数据（默认全局 batch 32、751 类、3 步）和单层线性网络替代 ResNet-50，几秒跑完。

下面两条命令在 CPU 上用 Gloo 拉起 2 个进程，分别跑全类分片和 20% 抽样的 Partial FC。

```bash
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel --sample-rate 0.2
```

0 号进程打印配置与第 1、3 步日志。在一次实测输出里，全类分片首步 `loss` 为 `18.49892`，抽样 `0.2` 为 `16.87822`，`acc` 均为 `0.0000`。

随机输入配 751 类时 `acc` 接近 0 属正常。假如给 751 个类打同样的分，普通交叉熵只有 `ln(751) ≈ 6.6`。这里用了 `--am`（AM-softmax，margin 0.35，scale 30），会给正类得分减去 `10.5`，所以初始 loss 明显更高。这批随机数据各类分数分布相近，抽样后分母里只剩约五分之一的项，第一步的 loss 就少了约 `ln(5) ≈ 1.61`，此时还没更新过一次参数，和训练效果无关。

追加 `--num-classes 10000` 可测零正类分片，合成标签仍在 `0..750`，1 号进程的 `5000..9999` 类无正样本但照样进分母。单进程 `python train.py --cpu --am` 的进程数为 1，不触发跨进程分片。

## 显存算例与数据流

以 1,000 万类、256 维 FP32 特征、8 张卡、全局 batch 512（DDP 下每卡本地 batch 64）和带 momentum 的 SGD 为例，估算各方案的理论张量大小。

| 方案（8 卡） | 每卡 FC 权重 + SGD 动量 | 单卡前向 logits |
| --- | --- | --- |
| 普通 DDP（每卡本地 batch 64） | 约 19.1 GiB | 约 2.4 GiB |
| 只切 FC，logits 拼回 0 号卡（全局 batch 512） | 约 2.4 GiB | 约 19.1 GiB（0 号卡） |
| 全类分片（`--sample-rate 1.0`） | 约 2.4 GiB | 约 2.4 GiB |
| Partial FC（`--sample-rate 0.2`） | 约 2.4 GiB | 约 0.48 GiB |

单层 1,000 万 × 256 的 FP32 权重占 `9.5 GiB`，加 SGD 动量后每张 DDP 卡常驻约 `19.1 GiB`。反向求导时会临时分配同等大小的 `.grad`（DDP 约 `9.5 GiB`，8 卡分片每卡约 `1.2 GiB`），下步前由 `zero_grad(set_to_none=True)` 释放。

前向时，各卡用 `DDP` 主干提特征并转 FP32，经 [utils.py](utils.py) 的 `GatherBatch` 汇总全局 batch（batch 512 时特征占 `512 KiB`）。[model.py](model.py) 的 `Classifier` 用本地分片算局部得分，外卡标签记 `-1`，[cross_entropy.py](cross_entropy.py) 的 `ModelParallelCrossEntropy` 用两次极小的 `all_reduce`（行最大值与指数和 / 正类得分，输入张量合计 `6 KiB`）算出精确 loss。

反向时，`ModelParallelCrossEntropy` 在各卡求出本地分片的得分梯度，本地 FC 权重梯度留在各卡，不跨卡求平均。同一张图片的特征梯度需要跨卡求和，由 `GatherBatch` 的 `reduce_scatter` 送回原进程，再乘进程数抵消 `DDP` 对主干梯度取平均的影响。

## Partial FC 边界与梯度验证

加 `--sample-rate < 1`（需同时加 `--model-parallel`）时，每个分片保留全部本地正类，再随机抽负类补足 `max(1, int(本地类数 * sample_rate))`。正类超预算则全留，无正类分片至少抽 1 个负类。

抽样改变了训练目标，loss 和 `acc` 仅针对抽中类别，近似全类 softmax，不能直接和全类 loss 比大小。它只缩小前反向 logits 和分类头计算，不减少常驻本地 FC 权重和 SGD 动量，求导时的 `.grad` 仍覆盖全部本地行，直到 `zero_grad(set_to_none=True)` 释放。

别拿两次 `train.py` 的 loss 对比梯度正确性，各分片按 `2019 + rank` 单独初始化且抽样随机选负类。对照普通 DDP 或稠密实现需权重、数据和抽样集合完全一致，跑 [test_parallel.py](test_parallel.py) 即可在 CPU 上核验。

```bash
python -m unittest
```

测试用 2 个 Gloo 进程在 `float64` 下核对全类、Partial FC、零正类分片、普通 softmax 和 AM-softmax 的 loss、主干梯度、FC 梯度与准确率，并检查极端 logits 和 FP16 防溢出。

## 真实图片与 GPU 训练

用真实图片需安装匹配的 `torchvision`，目录按 `ImageFolder` 组织（每人一个子目录，如 `train/id_0001/001.jpg`）。默认加载 ResNet-50 的 ImageNet 初值（离线加 `--no-pretrained`），输入缩放到 `384 × 192`（可在 [train.py](train.py) 里改），默认训 15 个 epoch。

```bash
torchrun --standalone --nproc-per-node=2 train.py \
  --data-path /path/to/train \
  --batch-size 32 \
  --num-classes 1000000 \
  --am --model-parallel --fp16
```

`--batch-size` 是全局 batch，须能被进程数整除。省略 `--num-classes` 按子目录数建分类头，填更大的数时多出的类别也会参与分母和梯度更新，会改变训练目标，只适合在小数据上测试大分类头切分。去掉 `--model-parallel` 即普通 DDP，追加 `--sample-rate 0.2` 可启用 Partial FC。单卡把 `torchrun --standalone --nproc-per-node=2` 换成 `python`，多卡也兼容旧参数 `--gpus 0,1`。

`--fp16` 和 `--bf16` 使用原生 `torch.autocast`，只作用于主干，特征立刻转 FP32 再进分类头和交叉熵以防指数和溢出。分片配 `--fp16` 自动启用 `ShardedGradScaler`，任一分片溢出都会让全体跳过该步。`--fp16` 需 CUDA，CUDA 上用 `--bf16` 需硬件支持。

## 适用边界与旧文入口

这里只演示按类分片的训练步，缺少训练断点保存/恢复、学习率调度和识别率评估（准确率或 mAP），实际训练可把 `Classifier`、`GatherBatch` 和 `ModelParallelCrossEntropy` 移植到自己的代码里。已实测本地 PyTorch 2.11（CPU/Gloo）和 Colab 单张 T4 上的 PyTorch 2.14.1（`--fp16`），没有测多卡吞吐和收敛效果。

- [如何支撑上亿类别的人脸训练？](https://bindog.github.io/blog/2019/09/05/gpu-memory-balanced-model-parallel/)
- [混合精度训练与模型并行适配](https://bindog.github.io/blog/2020/04/12/model-parallel-with-apex/)
- [再谈 triplet loss 和上亿类人脸训练](https://bindog.github.io/blog/2026/12/29/triplet-loss-and-model-parallel-revisited/)

早期单进程多卡 + Apex 代码见 [Apex 历史快照（`6dbb69d`）](https://github.com/bindog/pytorch-model-parallel/tree/6dbb69d6c9cd6a4a5e575e9cb5fe0430b4ed2d10)，当时的多进程版保留在 [dist 分支](https://github.com/bindog/pytorch-model-parallel/tree/dist)。
