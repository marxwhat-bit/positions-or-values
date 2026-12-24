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
# The revisions of weights/download_weights.sh.
REVISIONS = {
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
}


class ClipScorer:
    def __init__(self, name: str, device: str = "cuda"):
        self.name, self.device = name, device
        if name == "clip_h14":
            import open_clip
            from huggingface_hub import snapshot_download

            rid = HF_IDS["clip_h14_hf"]
            source = "local-dir:" + snapshot_download(rid, revision=REVISIONS[rid])
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(source, device=device)
            self.tokenizer = open_clip.get_tokenizer(source)
            self.model.eval()
            self.backend = "open_clip"
        else:
            from transformers import CLIPModel, CLIPProcessor

            rid = HF_IDS[name]
            self.model = CLIPModel.from_pretrained(rid, revision=REVISIONS[rid]).to(device).eval()
            # The paper pairs the transformers H/14 port with the L/14 processor.
            pid = HF_IDS["clip_l14"] if name == "clip_h14_hf" else rid
            self.proc = CLIPProcessor.from_pretrained(pid, revision=REVISIONS[pid])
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
