import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2):
        super().__init__()
        self.gamma = gamma

    def forward(self, preds, labels):
        preds = preds.view(-1, preds.size(-1))
        labels = labels.view(-1, 1)

        log_probs = F.log_softmax(preds, dim=1)
        probs = torch.exp(log_probs)

        target_probs = probs.gather(1, labels)
        target_log_probs = log_probs.gather(1, labels)
        loss = -torch.pow(1 - target_probs, self.gamma) * target_log_probs
        return loss.mean()


focal_loss = FocalLoss
