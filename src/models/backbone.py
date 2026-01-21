import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18


class R2Plus1D_Backbone(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()

        base = r2plus1d_18(weights="DEFAULT")

        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3   # <-- feature tap for flow consistency
        self.layer4 = base.layer4

        self.avgpool = base.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        x: [B, 3, T, H, W]
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)

        feat = self.layer3(x)   # [B, C, T', H', W']
        x = self.layer4(feat)

        pooled = self.avgpool(x).flatten(1)
        logits = self.fc(pooled)

        return logits, feat
