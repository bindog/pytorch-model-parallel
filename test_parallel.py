"""Compare the sharded training step with a small dense model on CPU."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from cross_entropy import ModelParallelCrossEntropy
from model import Classifier, sample_classes
from utils import GatherBatch, compute_batch_acc, get_class_split


def check_extreme_logits(rank):
    logits = torch.tensor([[-1000., 1., 2., 3., 4.], [0., 1., 1., -torch.inf, -torch.inf]],
                          requires_grad=True)
    labels = torch.tensor([0, 1])
    ref = F.cross_entropy(logits, labels)
    (7 * ref).backward()
    shard = logits.detach().chunk(2, 1)[rank].requires_grad_()
    target = labels if rank == 0 else torch.full_like(labels, -1)
    loss = ModelParallelCrossEntropy.apply(shard, target)
    (7 * loss).backward()
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(shard.grad, logits.grad.chunk(2, 1)[rank])
    torch.testing.assert_close(compute_batch_acc(shard, target, True), torch.tensor(0.5))

    # FP16 cannot represent the sum of 131072 equal exponentials.
    half = torch.zeros(1, 65536, dtype=torch.float16, requires_grad=True)
    loss = ModelParallelCrossEntropy.apply(half, target[:1])
    ref = F.cross_entropy(torch.zeros(1, 131072), labels[:1])
    torch.testing.assert_close(loss, ref)
    loss.backward()
    assert torch.isfinite(half.grad).all()


def check_step(rank, am, rate, labels):
    torch.manual_seed(42)
    x = torch.randn(8, 3, dtype=torch.float64)
    weight = torch.randn(11, 5, dtype=x.dtype, requires_grad=True)
    encoder = nn.Linear(3, 5, bias=False, dtype=x.dtype)
    head = Classifier(5, 11, am=am, sharded=True, sample_rate=rate).double()
    with torch.no_grad():
        head.weight.copy_(weight.chunk(2)[rank])

    # Replay the draw so the dense reference uses exactly the same denominator.
    torch.manual_seed(10 + rank)
    local = labels - head.start
    local = local.masked_fill((local < 0) | (local >= len(head.weight)), -1)
    with torch.random.fork_rng(devices=[]):
        rows = sample_classes(local, len(head.weight), rate)
    parts = [None, None]
    dist.all_gather_object(parts, rows + head.start)
    selected = torch.cat(parts)
    columns = torch.searchsorted(selected, labels)
    torch.testing.assert_close(selected[columns], labels)

    features = encoder(x)
    if am:
        scores = F.normalize(features) @ F.normalize(weight[selected]).T
        scores = (scores - 0.35 * F.one_hot(columns, len(selected)).double()) * 30
    else:
        scores = features @ weight[selected].T
    ref = F.cross_entropy(scores, columns)
    d_encoder, d_fc = torch.autograd.grad(7 * ref, (encoder.weight, weight))

    ddp = DDP(encoder)
    batch, ids = GatherBatch.apply(ddp(x.chunk(2)[rank]), labels.chunk(2)[rank])
    logits, target = head(batch, ids)
    loss = ModelParallelCrossEntropy.apply(logits, target)
    (7 * loss).backward()
    torch.testing.assert_close(loss, ref, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(head.weight.grad, d_fc.chunk(2)[rank], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(encoder.weight.grad, d_encoder, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(compute_batch_acc(logits, target, True),
                               (scores.argmax(1) == columns).float().mean())


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        check_extreme_logits(rank)
        labels = torch.tensor([0, 0, 5, 6, 8, 9, 10, 1])
        for am in (False, True):
            check_step(rank, am, 1.0, labels)
            check_step(rank, am, 0.2, labels)
            check_step(rank, am, 0.6, labels % 2)
    finally:
        dist.destroy_process_group()


class TestParallel(unittest.TestCase):
    def test_partitions(self):
        self.assertEqual(get_class_split(11, 3), [4, 4, 3])
        with self.assertRaises(ValueError):
            get_class_split(2, 3)
        with self.assertRaises(ValueError):
            Classifier(4, 10, sample_rate=0)

    def test_sampling(self):
        ids = torch.tensor([1, 5, 5, -1, 7])
        torch.testing.assert_close(sample_classes(ids, 10, 0.1), torch.tensor([1, 5, 7]))
        self.assertEqual(len(sample_classes(ids, 10, 0.5)), 5)
        self.assertEqual(len(sample_classes(torch.tensor([-1]), 2, 0.1)), 1)

    def test_distributed(self):
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "init").as_uri()
            torch.multiprocessing.spawn(worker, args=(url,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
