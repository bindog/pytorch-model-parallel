"""Cross entropy for class shards. Each rank sees the same global batch."""

import torch
import torch.distributed as dist


class ModelParallelCrossEntropy(torch.autograd.Function):
    """A local target of -1 means that the positive class lives on another rank."""

    @staticmethod
    def forward(ctx, logits, target):
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()  # Even the sum of unit exponentials can overflow FP16.
        maximum = logits.amax(dim=1)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        shifted = logits - maximum[:, None]

        # log(softmax(target)) would underflow for a very unlikely positive.
        index = target.clamp_min(0)[:, None]
        correct = shifted.gather(1, index).squeeze(1).masked_fill_(target < 0, 0)
        probs = shifted.exp_()
        stats = torch.stack((probs.sum(dim=1), correct))
        dist.all_reduce(stats)
        total, correct = stats
        ctx.save_for_backward(probs.div_(total[:, None]), target)
        return (total.log() - correct).mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        probs, target = ctx.saved_tensors
        scale = grad_output / len(target)
        grad = probs * scale
        delta = -(target >= 0).to(probs.dtype) * scale
        grad.scatter_add_(1, target.clamp_min(0)[:, None], delta[:, None])
        return grad, None
