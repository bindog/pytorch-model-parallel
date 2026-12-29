import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from cross_entropy import ModelParallelCrossEntropy
from model import Classifier, ft_net
from utils import GatherBatch, compute_batch_acc


def parse_args():
    parser = argparse.ArgumentParser(description="Train a replicated encoder and a class-sharded FC.")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true", help="use Gloo even if CUDA is available")
    device.add_argument("--gpus", help="legacy single-node launcher, e.g. 0,1")
    parser.add_argument("--data_path", "--data-path", help="ImageFolder root (default: 3 synthetic batches)")
    parser.add_argument("--no-pretrained", action="store_true", help="initialize ResNet-50 offline")
    parser.add_argument("--num_epochs", "--num-epochs", type=int)
    parser.add_argument("--batch_size", "--batch-size", type=int, default=32, help="global batch size")
    parser.add_argument("--num_classes", "--num-classes", type=int, default=0, help="0 infers class count")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--am", action="store_true", help="AM-softmax (margin 0.35, scale 30)")
    parser.add_argument("--model_parallel", "--model-parallel", action="store_true", help="split FC by class")
    parser.add_argument("--sample-rate", type=float, default=1.0, help="fraction of local classes to use")
    amp = parser.add_mutually_exclusive_group()
    amp.add_argument("--fp16", action="store_true")
    amp.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    if args.data_path == "":
        parser.error("--data-path must point to an ImageFolder directory")
    if args.num_epochs is None:
        args.num_epochs = 15 if args.data_path else 1
    if args.num_epochs < 1 or args.batch_size < 1 or args.num_classes < 0:
        parser.error("epochs and batch size must be positive, num_classes must be nonnegative")
    if not 0 < args.sample_rate <= 1 or (args.sample_rate < 1 and not args.model_parallel):
        parser.error("--sample-rate must be in (0, 1] and sampling requires --model-parallel")
    if args.gpus is not None:
        ids = args.gpus.split(",")
        if not all(i.isdigit() for i in ids) or len(set(ids)) != len(ids):
            parser.error("--gpus needs distinct comma-separated GPU ids")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        if not torch.cuda.is_available() or torch.cuda.device_count() < len(ids):
            parser.error("requested GPUs unavailable, use --cpu for a CPU demo")
        if len(ids) > 1 and "RANK" not in os.environ:
            os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run",
                                     "--standalone", f"--nproc-per-node={len(ids)}", *sys.argv])
    return args


def data_and_encoder(args):
    if args.data_path is None:
        classes = args.num_classes or 751
        count = args.batch_size * 3
        dataset = TensorDataset(torch.randn(count, 32), torch.randint(min(751, classes), (count,)))
        return dataset, nn.Linear(32, 256), classes

    from torchvision import datasets, transforms

    dataset = datasets.ImageFolder(args.data_path, transforms.Compose([
        transforms.Resize((384, 192), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]))
    return dataset, ft_net(256, not args.no_pretrained), max(args.num_classes, len(dataset.classes))


def train(args, device, rank, world):
    torch.manual_seed(2019)
    dataset, encoder, classes = data_and_encoder(args)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank)
    loader = DataLoader(dataset, batch_size=args.batch_size // world, sampler=sampler,
                        num_workers=2 if args.data_path and device.type == "cuda" else 0,
                        pin_memory=device.type == "cuda")
    sharded = args.model_parallel and world > 1
    torch.manual_seed(2019 + rank)
    encoder.to(device)
    with torch.device(device):
        head = Classifier(256, classes, am=args.am, sharded=sharded, sample_rate=args.sample_rate)
    if world > 1:
        encoder = DDP(encoder)
        if not sharded:
            head = DDP(head)
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=args.lr,
                                weight_decay=5e-4, momentum=0.9, nesterov=True)
    if sharded and args.fp16:
        # An overflow on one FC shard must skip the optimizer step on every rank.
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler()
    else:
        scaler = torch.amp.GradScaler(device.type, enabled=args.fp16)
    dtype = torch.float16 if args.fp16 else torch.bfloat16

    if rank == 0:
        print(f"{device} x {world} | {'ImageFolder' if args.data_path else 'synthetic'} | "
              f"{classes} classes | global batch {args.batch_size} | sample rate {args.sample_rate}")
    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        start = time.perf_counter()
        seen = 0
        for step, (images, labels) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=args.fp16 or args.bf16):
                features = encoder(images)
            features = features.float()
            if sharded:
                features, labels = GatherBatch.apply(features, labels)
            logits, target = head(features, labels)
            loss = (ModelParallelCrossEntropy.apply(logits, target) if sharded
                    else F.cross_entropy(logits, target))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(images) * world
            if step == 1 or step % 10 == 0 or step == len(loader):
                stats = torch.stack((loss.detach(), compute_batch_acc(logits, target, sharded)))
                if world > 1 and not sharded:
                    dist.all_reduce(stats)
                    stats /= world
                if rank == 0:
                    value, accuracy = stats.tolist()
                    speed = seen / (time.perf_counter() - start)
                    scale = f" scale={scaler.get_scale():g}" if args.fp16 else ""
                    print(f"epoch {epoch + 1} step {step} loss={value:.5f}{scale} "
                          f"acc={accuracy:.4f} examples/s={speed:.1f}", flush=True)
            del logits  # Release this batch's class scores before allocating the next batch.


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.batch_size % world:
        raise ValueError("global batch size must be divisible by WORLD_SIZE")
    cuda = not args.cpu and torch.cuda.is_available()
    if args.fp16 and not cuda:
        raise ValueError("--fp16 needs CUDA, use --bf16 or FP32 on CPU")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        if args.bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("--bf16 needs hardware support, use --fp16 or FP32")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        train(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
