[中文](README.md)

# Class-Parallel Training in PyTorch

Face recognition and person re-ID usually train embeddings with one class per identity. At millions of identities, standard DistributedDataParallel (DDP) stores the entire fully connected (FC) head on every GPU, while splitting FC weights and gathering the full score matrix (logits) onto GPU 0 still concentrates the logits memory on GPU 0.

This repo keeps the backbone in `DDP` and shards both the FC layer and cross-entropy via native `torchrun` and AMP, exchanging only a few per-image statistics for exact cross-entropy, with optional Partial FC sampling and no Apex.

## Quick Start on CPU

Install [PyTorch](https://pytorch.org/get-started/locally/) only, with no images, GPU, or `torchvision`. Without `--data-path`, [train.py](train.py) runs 3 synthetic batches (default global batch 32, 751 classes) through a single linear layer instead of ResNet-50 and finishes in seconds.

Launch two CPU processes over Gloo to compare full class sharding with 20% Partial FC.

```bash
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel
torchrun --standalone --nproc-per-node=2 train.py --cpu --am --model-parallel --sample-rate 0.2
```

Rank 0 prints the setup along with steps 1 and 3. In one sample run, step-1 `loss` is `18.49892` (full sharding) and `16.87822` (`0.2`), both with `acc=0.0000`.

Near-zero accuracy is expected on 751 random classes. Equal scores across 751 classes would give a plain cross-entropy of `ln(751) ≈ 6.6`, while `--am` (AM-softmax, margin 0.35, scale 30) subtracts `10.5` from positive scores and raises the starting loss. On these random inputs all classes share similar score distributions, so keeping about a fifth of the denominator terms drops step-1 loss by roughly `ln(5) ≈ 1.61` before any parameter update, unrelated to training quality.

Add `--num-classes 10000` to test an empty-positive shard, since synthetic labels stay in `0..750` while rank 1's `5000..9999` negatives still enter softmax. Single-process `python train.py --cpu --am` uses `world_size = 1` and skips cross-rank sharding.

## Memory Estimate and Dataflow

Theoretical tensor sizes in GiB for 10M classes, 256-dim FP32 features, 8 GPUs, global batch 512 (local batch 64 per GPU under DDP), and SGD with momentum.

| Setup (8 GPUs) | FC weight + SGD momentum (per GPU) | Forward logits (per GPU) |
| --- | --- | --- |
| Standard DDP (local batch 64) | ~19.1 GiB | ~2.4 GiB |
| Split FC, gather logits on GPU 0 (global batch 512) | ~2.4 GiB | ~19.1 GiB (GPU 0) |
| Full sharding (`--sample-rate 1.0`) | ~2.4 GiB | ~2.4 GiB |
| Partial FC (`--sample-rate 0.2`) | ~2.4 GiB | ~0.48 GiB |

A 10M × 256 FP32 weight matrix takes `9.5 GiB`, so weights plus SGD momentum keep `~19.1 GiB` resident per DDP GPU. Backward temporarily allocates a matching `.grad` tensor (`~9.5 GiB` under DDP, `~1.2 GiB` per rank with 8 shards) that `zero_grad(set_to_none=True)` releases before the next step.

Forward runs each rank's `DDP` encoder, casts features to FP32, and calls `GatherBatch` in [utils.py](utils.py) to share the global batch (`512 KiB` for batch 512). `Classifier` in [model.py](model.py) computes local logits with off-rank targets set to `-1`, and `ModelParallelCrossEntropy` in [cross_entropy.py](cross_entropy.py) computes exact loss via two tiny `all_reduce` ops (row max and exp-sum plus target logit, `6 KiB` of input tensors total).

In backward, `ModelParallelCrossEntropy` computes each rank's local logit gradients, and local FC weight gradients stay on their owning rank without cross-rank averaging. Feature gradients for each image must be summed across shards, so `GatherBatch` sends them back to each originating rank via `reduce_scatter` and multiplies by `world_size` to cancel `DDP`'s averaging of encoder gradients.

## Partial FC Trade-Offs and Verification

Passing `--sample-rate < 1` (requires `--model-parallel`) keeps every local positive in the batch and samples random negatives up to `max(1, int(local_classes * sample_rate))`. Positives may exceed that budget, and a shard without positives still draws at least one negative.

Sampling changes the objective so loss and `acc` cover only the sampled subset, approximating full softmax rather than matching its raw loss. It shrinks logits and head compute, while local FC weights and SGD momentum stay resident and backward `.grad` still spans all local rows until `zero_grad(set_to_none=True)` releases it.

Do not compare printed losses across separate `train.py` runs to verify gradients, as each shard seeds with `2019 + rank` and sampling draws random negatives. Comparing DDP or dense training against sharding requires identical weights, batches, and sampled classes, verified on CPU by [test_parallel.py](test_parallel.py).

```bash
python -m unittest
```

The test spawns two Gloo processes in `float64` and verifies loss, encoder gradients, FC gradients, and accuracy across full classes, Partial FC, a zero-positive shard, plain softmax, AM-softmax, extreme logits, and FP16 overflow safety.

## Training on Images and GPUs

Real images need a matching `torchvision` build and an `ImageFolder` root with one folder per identity (e.g. `train/id_0001/001.jpg`). By default the script loads ImageNet pretrained ResNet-50 weights (pass `--no-pretrained` offline), resizes inputs to `384 × 192` (editable in [train.py](train.py)), and runs 15 epochs.

```bash
torchrun --standalone --nproc-per-node=2 train.py \
  --data-path /path/to/train \
  --batch-size 32 \
  --num-classes 1000000 \
  --am --model-parallel --fp16
```

`--batch-size` is the global batch and must divide evenly by the process count. Omit `--num-classes` to match the folder count, since setting a larger value still puts those extra classes into the denominator and gradients, changing the training objective and serving only to test sharding on a small dataset. Drop `--model-parallel` for standard DDP, or append `--sample-rate 0.2` for Partial FC. On a single GPU replace `torchrun --standalone --nproc-per-node=2` with `python`, and legacy single-node `--gpus 0,1` still works.

`--fp16` and `--bf16` apply native `torch.autocast` to the encoder only, casting features to FP32 before the head and cross-entropy to prevent exponential sum overflow. Sharded `--fp16` uses `ShardedGradScaler` so an overflow on any shard skips the step on all ranks. `--fp16` requires CUDA, and `--bf16` on CUDA requires hardware support.

## Scope and Related Posts

This demo covers only the class-parallel training step. It has no checkpoint saving or resuming, no LR schedule, and no evaluation loop for recognition accuracy or mAP, so real projects should port `Classifier`, `GatherBatch`, and `ModelParallelCrossEntropy` into their own pipeline. Verified locally on PyTorch 2.11 (CPU/Gloo) and on a single Google Colab T4 GPU with PyTorch 2.14.1 (`--fp16`), without measuring multi-GPU throughput or convergence.

Related blog posts (in Chinese)

- [Scaling face training to 100M+ classes](https://bindog.github.io/blog/2019/09/05/gpu-memory-balanced-model-parallel/)
- [Mixed precision training with model parallelism](https://bindog.github.io/blog/2020/04/12/model-parallel-with-apex/)
- [Revisiting triplet loss and 100M-class face training](https://bindog.github.io/blog/2026/12/29/triplet-loss-and-model-parallel-revisited/)

Earlier single-process Apex code is archived at the [Apex snapshot (`6dbb69d`)](https://github.com/bindog/pytorch-model-parallel/tree/6dbb69d6c9cd6a4a5e575e9cb5fe0430b4ed2d10), and the earlier multi-process version lives on the [dist branch](https://github.com/bindog/pytorch-model-parallel/tree/dist).
