import torch.nn as nn
from src.models.backbone import R2Plus1D_Backbone


class FGSTCN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = R2Plus1D_Backbone(num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)  # (logits, feat)
