from __future__ import annotations

from torch import nn


class Sparse4DBackbone(nn.Module):
    """Export-friendly wrapper for Sparse4D backbone(+neck).

    Input:
      - img: (B, N, 3, H, W) float32/float16
    Output:
      - feature maps list: 4 tensors shaped (B, N, C, hi, wi)
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, img):
        feats = self.model.extract_feat(img, metas=None)
        # torch.onnx.export prefers explicit tuple outputs over python list
        return tuple(feats)

