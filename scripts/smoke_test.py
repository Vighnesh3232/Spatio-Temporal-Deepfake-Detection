import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import cv2

from src.models.fgstcn import FGSTCN
from src.utils.flow import compute_flow_farneback
from src.losses.flow_consistency import flow_consistency_loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FGSTCN().to(device)

    # dummy clip [B,3,T,H,W]
    B, T, H, W = 1, 16, 224, 224
    x = torch.randn(B, 3, T, H, W, device=device)
    y = torch.tensor([0], device=device)

    logits, feat = model(x)  # feat: [B, 256, T', 28, 28]
    loss_cls = nn.CrossEntropyLoss()(logits, y)

    # Make two dummy RGB frames to compute flow (CPU numpy)
    f1 = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
    f2 = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
    flow_hw2 = compute_flow_farneback(f1, f2)  # [H,W,2]

    # Downsample flow to feature resolution (28x28)
    flow_small = cv2.resize(flow_hw2, (28, 28), interpolation=cv2.INTER_AREA)
    flow_small[..., 0] *= (28 / W)
    flow_small[..., 1] *= (28 / H)

    flow_t = torch.from_numpy(flow_small).to(device).unsqueeze(0)  # [1,28,28,2]

    feat_t  = feat[:, :, 0].contiguous()
    feat_t1 = feat[:, :, 1].contiguous()
    loss_flow = flow_consistency_loss(feat_t, feat_t1, flow_t)

    loss = loss_cls + 0.1 * loss_flow
    loss.backward()

    print("OK | cls:", float(loss_cls.detach()), "| flow:", float(loss_flow.detach()), "| total:", float(loss.detach()))
    print("CUDA:", torch.cuda.is_available())


if __name__ == "__main__":
    main()
