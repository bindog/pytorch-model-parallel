[中文](README.md)

# Class-parallel training in PyTorch

What happens if you train on 751 identities with a classifier that has three million outputs? Some GPUs will never see a positive class in their shard. Their negative logits still contribute to the softmax denominator.

This demo partitions the classifier by class. Each process stores its own rows and computes cross entropy without gathering the full logits on GPU 0.

## Try it on CPU

Install [PyTorch](https://pytorch.org/get-started/locally/) (tested with 2.11 and 2.14). Each command runs three synthetic batches with a linear encoder. No images or pretrained weights are needed.

```bash
python train.py --cpu --am --model-parallel
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel --sample-rate 0.2
```

- The default `--sample-rate 1` uses all classes. Partial FC at `0.2` keeps every local positive and fills the remaining budget with random negatives. Positives can exceed the budget. A shard without positives still samples at least one negative.
- Loss and accuracy only cover the sampled classes. Sampling reduces the number of logits, but each process still allocates its full local weights, gradients and SGD momentum.
- Run `python -m unittest` to compare the loss and both encoder and classifier gradients with dense cross entropy over the same classes.

## Train on images

Install a matching torchvision build. Use an ImageFolder directory with one subdirectory per identity. ResNet-50 starts from ImageNet weights by default. Pass `--no-pretrained` to run offline.

```bash
torchrun --standalone --nproc-per-node=2 train.py --data_path /path/to/train \
    --batch_size 32 --num_classes 1000000 --am --model_parallel --fp16
```

`--batch_size` is global and must be divisible by the process count. The number of subdirectories determines the class count unless you specify a larger `--num_classes`. On a single GPU, replace `torchrun --standalone --nproc-per-node=2` with `python`. The original single-node `--gpus=0,1` launcher still works.

With `--model_parallel`, DDP wraps only the encoder and the classifier shards update independently. Omit it to replicate the classifier too. Use `--am` for AM-softmax (margin 0.35, scale 30). Native `--fp16` and `--bf16` autocast the encoder. The classifier and loss stay in FP32. Apex is no longer required.

## Related posts (Chinese)

- [Splitting a large classifier across GPUs](https://bindog.github.io/blog/2019/09/05/gpu-memory-balanced-model-parallel/)
- [Mixed precision and model parallelism](https://bindog.github.io/blog/2020/04/12/model-parallel-with-apex/)
- [Revisiting triplet loss and large-scale training](https://bindog.github.io/blog/2026/12/29/triplet-loss-and-model-parallel-revisited/)

The original examples are available in the [single-process Apex snapshot](https://github.com/bindog/pytorch-model-parallel/tree/6dbb69d6c9cd6a4a5e575e9cb5fe0430b4ed2d10) and the [dist branch](https://github.com/bindog/pytorch-model-parallel/tree/dist).
