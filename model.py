# Adapted from https://github.com/layumi/Person_reID_baseline_pytorch
# and https://github.com/ZhaoJ9014/face.evoLVe.PyTorch/blob/master/head/metrics.py
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from utils import get_class_split


def ft_net(feature_dim, pretrained=True):
    from torchvision import models

    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, feature_dim)
    return model


def sample_classes(target, count, rate):
    """Keep every local positive, even when they exceed the sampling budget."""
    positive = target[target >= 0].unique()
    budget = max(1, int(count * rate))
    if len(positive) >= budget:
        return positive
    scores = torch.rand(count, device=target.device)
    scores[positive] = 2
    return scores.topk(budget, sorted=False).indices.sort().values


class Classifier(nn.Module):
    def __init__(self, feature_dim, num_classes, *, am=False, sharded=False, sample_rate=1.0):
        super().__init__()
        if not 0 < sample_rate <= 1:
            raise ValueError("sample_rate must be in (0, 1]")
        rank = dist.get_rank() if sharded else 0
        sizes = get_class_split(num_classes, dist.get_world_size() if sharded else 1)
        self.start = sum(sizes[:rank])
        self.am = am
        self.sample_rate = sample_rate
        self.weight = nn.Parameter(torch.empty(sizes[rank], feature_dim))
        if am:
            nn.init.uniform_(self.weight, -1, 1)
            with torch.no_grad():
                self.weight.div_(self.weight.norm(dim=1, keepdim=True).clamp_min_(1e-12))
        else:
            nn.init.uniform_(self.weight, -feature_dim ** -0.5, feature_dim ** -0.5)

    def forward(self, features, labels):
        weight = self.weight
        target = labels - self.start
        target = torch.where((target >= 0) & (target < len(weight)), target, -1)
        if self.sample_rate < 1:
            rows = sample_classes(target, len(weight), self.sample_rate)
            weight = weight[rows]
            target = torch.where(target >= 0, torch.searchsorted(rows, target), -1)

        if not self.am:
            return F.linear(features, weight), target
        logits = F.linear(F.normalize(features), F.normalize(weight)).clamp_(-1, 1)
        margin = (target >= 0).to(logits.dtype) * -0.35
        logits.scatter_add_(1, target.clamp_min(0)[:, None], margin[:, None])
        return logits.mul_(30), target
