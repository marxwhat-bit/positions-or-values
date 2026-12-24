"""Image-text alignment: cosine similarity of L2-normalised CLIP embeddings (no x100 scaling).

B/32 and L/14 use the Hugging Face ``transformers`` CLIP implementation with the processor's
truncation. H/14 (LAION-2B) is available through ``open_clip`` (used for the LaViDa-O
temperature experiment) or through the ``transformers`` port of the same weights.
"""
from __future__ import annotations

import numpy as np
import torch

HF_IDS = {
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_l14": "openai/clip-vit-large-patch14",
    "clip_h14_hf": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
}
OPEN_CLIP_H14 = ("ViT-H-14", "hf-hub:laion/CLIP-ViT-H-14-laion2B-s32B-b79K")


class ClipScorer:
    def __init__(self, name: str, device: str = "cuda", revision: str | None = None):
        self.name, self.device = name, device
        if name == "clip_h14":
            import open_clip

            self.model, _, self.preprocess = open_clip.create_model_and_transforms(OPEN_CLIP_H14[1], device=device)
            self.tokenizer = open_clip.get_tokenizer(OPEN_CLIP_H14[1])
            self.model.eval()
            self.backend = "open_clip"
        else:
            from transformers import CLIPModel, CLIPProcessor

            rid = HF_IDS[name]
            self.model = CLIPModel.from_pretrained(rid, revision=revision).to(device).eval()
            # The paper pairs the transformers H/14 port with the L/14 processor.
            self.proc = CLIPProcessor.from_pretrained(HF_IDS["clip_l14"] if name == "clip_h14_hf" else rid)
            self.backend = "hf"

    @torch.no_grad()
    def __call__(self, pil_images, prompts) -> np.ndarray:
        if self.backend == "hf":
            inputs = self.proc(text=list(prompts), images=list(pil_images), return_tensors="pt",
                               padding=True, truncation=True).to(self.device)
            out = self.model(**inputs)
            ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        else:
            img = torch.stack([self.preprocess(im) for im in pil_images]).to(self.device)
            txt = self.tokenizer(list(prompts)).to(self.device)
            ie = self.model.encode_image(img).float()
            te = self.model.encode_text(txt).float()
            ie = ie / ie.norm(dim=-1, keepdim=True)
            te = te / te.norm(dim=-1, keepdim=True)
        return (ie * te).sum(-1).float().cpu().numpy().astype(np.float32)
