"""Image-text alignment: cosine similarity of L2-normalised CLIP embeddings (no x100 scaling).

B/32 and L/14 use the Hugging Face ``transformers`` CLIP implementation with the processor's
truncation. H/14 (LAION-2B) is available through ``open_clip`` (the default used for the
LaViDa-O temperature study) or through the ``transformers`` port of the same weights.
"""
from __future__ import annotations

import numpy as np
import torch

HF_IDS = {
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_l14": "openai/clip-vit-large-patch14",
    "clip_h14_hf": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
}
REVISIONS = {
    "clip_b32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "clip_l14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "clip_h14_hf": "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
}


class ClipScorer:
    def __init__(self, name: str, device: str = "cuda", revision: str | None = None, half=False):
        self.name, self.device = name, device
        if name == "clip_h14":
            import open_clip

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(HF_IDS["clip_h14_hf"], "open_clip_model.safetensors",
                                   revision=revision or REVISIONS["clip_h14_hf"])
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                "ViT-H-14", pretrained=path, device=device)
            self.tokenizer = open_clip.get_tokenizer("ViT-H-14")
            self.model.eval()
            self.backend = "open_clip"
        else:
            from transformers import CLIPModel, CLIPProcessor

            rid = HF_IDS[name]
            revision = revision or REVISIONS[name]
            options = {"attn_implementation": "eager"} if name == "clip_h14_hf" else {}
            if half:
                # aMUSEd scored its batches in the generator environment.
                options["torch_dtype"] = torch.float16
            self.model = CLIPModel.from_pretrained(rid, revision=revision, **options).to(device).eval()
            # The paper pairs the transformers H/14 port with the L/14 processor.
            proc = "clip_l14" if name == "clip_h14_hf" else name
            self.proc = CLIPProcessor.from_pretrained(
                HF_IDS[proc], revision=revision if proc == name else REVISIONS[proc])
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
