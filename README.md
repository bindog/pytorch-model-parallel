[English](README_EN.md)

# 显存均衡的模型并行训练

假设只有 751 个人，硬把最后一层 FC 的输出维数改成 300 万，后面几张卡一个正样本也分不到，它们算出来的结果还有用吗？

有。它们算的负类照样要进 softmax 的分母。这个 Demo 把 FC 按类别切开，每个进程只存自己那几行权重，算交叉熵时也不用把所有 logits 拼回 0 号卡。

## 先在 CPU 上跑一下

只需安装 [PyTorch](https://pytorch.org/get-started/locally/)（在 2.11 和 2.14 上试过）。下面两条命令各跑 3 个 batch，使用随机输入和一个线性层代替图片和 ResNet-50。

```bash
python train.py --cpu --am --model-parallel
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel --sample-rate 0.2
```

- 默认 `--sample-rate 1`，算全部类别。改成 `0.2` 就是 Partial FC。每个分片先保留这批样本命中的所有正类，再随机抽负类补足两成。正类超过预算就全留，没命中正类的分片至少抽一个负类。
- 抽样后，loss 和准确率只针对选中的类别。省下来的是参与计算的列数，本地 FC 权重、梯度和 SGD 的动量仍按完整分片分配。
- 用 `python -m unittest` 在 CPU 上对照同一组类别的普通交叉熵，检查 loss、主干和 FC 的梯度。

## 用自己的图片

再安装与 PyTorch 匹配的 torchvision。训练目录按 ImageFolder 组织，每人一个子目录。默认加载 ResNet-50 的 ImageNet 权重，离线可加 `--no-pretrained`。

```bash
torchrun --standalone --nproc-per-node=2 train.py --data_path /path/to/train \
    --batch_size 32 --num_classes 1000000 --am --model_parallel --fp16
```

`--batch_size` 是全局 batch，需能被进程数整除。省略 `--num_classes` 时按目录数建分类器，填个更大的数就能复现开头的例子。单卡把 `torchrun --standalone --nproc-per-node=2` 换成 `python` 即可。老命令里的 `--gpus=0,1` 也能用。

开启 `--model_parallel` 后只给主干包 DDP，FC 分片各自更新。去掉它可以跑普通数据并行。`--am` 使用 AM-softmax（margin 0.35，scale 30）。`--fp16` 或 `--bf16` 只用于主干，分类头和交叉熵用 FP32，不依赖 Apex。

## 相关文章

- [如何支撑上亿类别的人脸训练？](https://bindog.github.io/blog/2019/09/05/gpu-memory-balanced-model-parallel/)
- [混合精度训练与模型并行适配](https://bindog.github.io/blog/2020/04/12/model-parallel-with-apex/)
- [再谈 triplet loss 和上亿类人脸训练](https://bindog.github.io/blog/2026/12/29/triplet-loss-and-model-parallel-revisited/)

旧文中的单进程多卡代码见 [Apex 版](https://github.com/bindog/pytorch-model-parallel/tree/6dbb69d6c9cd6a4a5e575e9cb5fe0430b4ed2d10)，当时的多进程实现保留在 [dist 分支](https://github.com/bindog/pytorch-model-parallel/tree/dist)。
