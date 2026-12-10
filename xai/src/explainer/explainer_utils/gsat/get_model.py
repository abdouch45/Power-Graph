"""Loss, prediction and MLP helpers for GSAT."""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import InstanceNorm


class Criterion(nn.Module):
    """Loss for binary, multiclass or multi-label tasks."""
    def __init__(self, num_class, multi_label):
        """Store the task type."""
        super(Criterion, self).__init__()
        self.num_class = num_class
        self.multi_label = multi_label
        print(f'[INFO] Using multi_label: {self.multi_label}')

    def forward(self, logits, targets):
        """Compute the loss."""
        if self.num_class == 2 and not self.multi_label:
            loss = F.binary_cross_entropy_with_logits(logits, targets.float())
        elif self.num_class > 2 and not self.multi_label:
            loss = F.cross_entropy(logits, targets.float())
        else:
            is_labeled = targets == targets
            loss = F.binary_cross_entropy_with_logits(logits[is_labeled], targets[is_labeled].float())
        return loss


def get_preds(logits, multi_label):
    """Predicted labels from logits."""
    if multi_label:
        preds = (logits.sigmoid() > 0.5).float()
    elif logits.shape[1] > 1:
        preds = logits.argmax(dim=1).float()
    else:
        preds = (logits.sigmoid() > 0.5).float()
    return preds


class BatchSequential(nn.Sequential):
    """Sequential model that passes the batch vector to InstanceNorm layers."""
    def forward(self, inputs, batch):
        """Run the layers in order."""
        for module in self._modules.values():
            if isinstance(module, (InstanceNorm)):
                inputs = module(inputs, batch)
            else:
                inputs = module(inputs)
        return inputs


class MLP(BatchSequential):
    """MLP with InstanceNorm, ReLU and dropout between layers."""
    def __init__(self, channels, dropout, bias=True):
        """Build the layers from a list of sizes."""
        m = []
        for i in range(1, len(channels)):
            m.append(nn.Linear(channels[i - 1], channels[i], bias))

            if i < len(channels) - 1:
                m.append(InstanceNorm(channels[i]))
                m.append(nn.ReLU())
                m.append(nn.Dropout(dropout))

        super(MLP, self).__init__(*m)