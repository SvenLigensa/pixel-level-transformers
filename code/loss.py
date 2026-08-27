import torch
import torch.nn as nn


class L1Loss(nn.Module):
    """Mean absolute error"""

    def __init__(self, ignore_value=0.0, lower_threshold=0.0):
        super().__init__()
        self.ignore_value = ignore_value
        self.lower_threshold = lower_threshold

    def forward(self, out, target):
        out, target = torch.squeeze(out), torch.squeeze(target)
        # More resilient: out, target = torch.flatten(out), torch.flatten(target)

        if self.ignore_value is not None:
            out = out[target != self.ignore_value]
            target = target[target != self.ignore_value]

        if self.lower_threshold > 0:
            out = out[target > self.lower_threshold]
            target = target[target > self.lower_threshold]

        if out.numel() == 0:
            return torch.tensor(float("nan"), device=out.device)

        loss = torch.abs(target - out)

        return loss.mean()
