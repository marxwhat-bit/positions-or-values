"""Inception-v3 features in the feature space used for every FID in the paper.

torch-fidelity's ``inception-v3-compat`` network with clean-fid's PIL-bicubic 299x299
resizer. This is the space of the ImageNet-256 statistics released with Halton-MaskGIT,
and the COCO-30k reference is built with the same extractor (see
``scripts/build_coco_reference.py``).

Generated images are resized directly from their native resolution (256, 512 or 1024 px)
to 299 px. The COCO reference images are first resized so that the shorter side is 256 px
and centre-cropped to 256x256, then resized to 299 px.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class InceptionFeat:
    """Maps (B, 3, H, W) tensors in [-1, 1] or uint8 HxWx3 arrays to 2048-d pool features."""

    def __init__(self, device: str = "cuda", workers: int = 8):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        from cleanfid import resize as clean_resize

        self.device = device
        self.net = FeatureExtractorInceptionV3(
            name="inception-v3-compat", features_list=["2048", "logits_unbiased"]
        ).to(device).eval()
        self._resizer = clean_resize.make_resizer("PIL", False, "bicubic", (299, 299))
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def _to_uint8(self, arrays: list[np.ndarray], convention="png") -> torch.Tensor:
        out = list(self._pool.map(self._resizer, arrays))
        arr = np.stack(out).transpose(0, 3, 1, 2)
        # The original tensor readers kept the transposed strides. The PNG
        # reader made a contiguous array before passing it to Inception.
        if convention == "maskgit":
            return torch.from_numpy(arr).to(self.device, dtype=torch.uint8)
        if convention == "png":
            arr = np.ascontiguousarray(arr)
        return torch.from_numpy(arr).to(torch.uint8).to(self.device)

    @torch.no_grad()
    def from_tensor(self, img_batch: torch.Tensor, convention: str = "reference") -> np.ndarray:
        """Images in [-1, 1], shape (B, 3, H, W).

        ``convention`` reproduces the exact float expression of each pipeline in the paper:
        "reference" ((x + 1) / 2 * 255, used to build the COCO-30k reference) or
        "maskgit" ((x + 1) * 127.5, used for the generated MaskGIT images).
        """
        x = img_batch.float()
        if convention == "reference":
            x = torch.clip((x + 1) / 2 * 255, 0, 255)
        elif convention == "maskgit":
            x = ((x + 1) * 127.5).clamp(0, 255)
        else:
            raise ValueError(convention)
        x = x.cpu().numpy().transpose(0, 2, 3, 1)
        feats, _ = self.net(self._to_uint8([x[i] for i in range(len(x))], convention))
        return feats.float().cpu().numpy()

    @torch.no_grad()
    def from_uint8(self, images: list[np.ndarray]) -> np.ndarray:
        """Decoded PNG images as uint8 arrays of shape (H, W, 3)."""
        feats, _ = self.net(self._to_uint8([im.astype(np.float32) for im in images]))
        return feats.float().cpu().numpy()
