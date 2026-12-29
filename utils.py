import torch
import torch.distributed as dist

try:
    from torch.distributed import all_gather_single, reduce_scatter_single
except ImportError:  # Older PyTorch releases use the original collective names.
    from torch.distributed import all_gather_into_tensor as all_gather_single
    from torch.distributed import reduce_scatter_tensor as reduce_scatter_single


def get_class_split(num_classes, num_gpus):
    if not 0 < num_gpus <= num_classes:
        raise ValueError("each rank needs at least one class")
    size, extra = divmod(num_classes, num_gpus)
    return [size + (i < extra) for i in range(num_gpus)]


def _gather(x):
    out = x.new_empty(len(x) * dist.get_world_size(), *x.shape[1:])
    all_gather_single(out, x.contiguous())
    return out


class GatherBatch(torch.autograd.Function):
    """Gather equal-sized batches for a class-sharded head after a DDP encoder."""

    @staticmethod
    def forward(ctx, features, labels):
        return _gather(features), _gather(labels)

    @staticmethod
    def backward(ctx, grad, unused):
        size = dist.get_world_size()
        local = grad.new_empty(len(grad) // size, grad.size(1))
        reduce_scatter_single(local, grad.contiguous())
        # The loss already used a global mean. Only DDP averages gradients again.
        return local.mul_(size), None


@torch.no_grad()
def compute_batch_acc(logits, target, sharded):
    score, pred = logits.max(dim=1)
    hit = pred == target
    if sharded:
        # Ranks own consecutive classes, so argmax breaks ties as in a dense FC.
        candidates = _gather(torch.stack((score, hit))).view(-1, 2, len(hit))
        best = candidates[:, 0].argmax(dim=0, keepdim=True)
        hit = candidates[:, 1].gather(0, best)
    return hit.float().mean()
