"""Export friendly wrappers around the public checkpoints.

Each wrapper is a plain torch module with fixed shapes and float or int32 inputs, so the same module
is (a) the PyTorch reference for the drift report and (b) the graph handed to the converters.

OWL-ViT B/32 (google/owlvit-base-patch32, Apache 2.0) is split in two graphs:

  image tower  pixels NHWC float [1, 768, 768, 3] in 0..1
               -> class_embeds [1, 576, 512] (L2 normalised), logit_shift [1, 576],
                  logit_scale [1, 576], boxes [1, 576, 4] (cx, cy, w, h in 0..1)
  text tower   input_ids int32 [1, 16] (CLIP BPE, start, tokens, end, zero padding)
               -> text_embed [1, 512] (L2 normalised)

The prompt dependent part of the detector head is one dot product per patch and word:
    logit[p, q] = (class_embeds[p] . text_embed[q] + logit_shift[p]) * logit_scale[p]
which the app computes itself, so any word works at runtime with no re export. This is the same
math as OwlViTClassPredictionHead in transformers.

MobileSAM (ChaoningZhang/MobileSAM, Apache 2.0) is split the usual SAM way:

  encoder      pixels NHWC float [1, 1024, 1024, 3] in 0..1, image resized so its longest side is
               1024 and padded bottom and right with the SAM pixel mean (so the padding normalises
               to exactly 0, as in SAM's own preprocess) -> embeddings [1, 256, 64, 64]
  box decoder  embeddings [1, 256, 64, 64], box [1, 4] (x0, y0, x1, y1 in the 1024 frame)
               -> mask_logits [1, 256, 256] (the 1024 frame at quarter resolution), iou [1]
"""
from __future__ import annotations

import torch
from torch import nn

OWL_ID = "google/owlvit-base-patch32"
OWL_SIZE = 768
OWL_PATCHES = (OWL_SIZE // 32) ** 2  # 576
OWL_TEXT_LEN = 16
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

SAM_SIZE = 1024
SAM_MEAN = (123.675, 116.28, 103.53)
SAM_STD = (58.395, 57.12, 57.375)


class OwlImageTower(nn.Module):
    def __init__(self, det):
        super().__init__()
        self.det = det
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor):
        x = pixels.permute(0, 3, 1, 2)
        x = (x - self.mean) / self.std
        feature_map, _ = self.det.image_embedder(pixel_values=x)
        b, h, w, d = feature_map.shape
        feats = feature_map.reshape(b, h * w, d)
        head = self.det.class_head
        ce = head.dense0(feats)
        ce = ce / (torch.linalg.norm(ce, dim=-1, keepdim=True) + 1e-6)
        shift = head.logit_shift(feats).squeeze(-1)
        scale = (head.elu(head.logit_scale(feats)) + 1).squeeze(-1)
        boxes = self.det.box_predictor(feats, feature_map)
        return ce, shift, scale, boxes


class OwlTextTower(nn.Module):
    def __init__(self, det):
        super().__init__()
        self.text = det.owlvit.text_model
        self.proj = det.owlvit.text_projection

    def forward(self, input_ids: torch.Tensor):
        ids = input_ids.to(torch.int64)
        out = self.text(input_ids=ids)  # causal mask: padding after the end token cannot reach it
        t = self.proj(out.pooler_output)
        return t / (torch.linalg.norm(t, dim=-1, keepdim=True) + 1e-6)


def load_owl(device: str = "cpu"):
    from transformers import OwlViTForObjectDetection

    det = OwlViTForObjectDetection.from_pretrained(OWL_ID).eval().to(device)
    return det


class SamEncoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.enc = sam.image_encoder
        self.register_buffer("mean", torch.tensor(SAM_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(SAM_STD).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor):
        x = pixels.permute(0, 3, 1, 2) * 255.0
        x = (x - self.mean) / self.std
        return self.enc(x)


class SamBoxDecoder(nn.Module):
    """One box prompt, single mask output (SAM's multimask_output=False path)."""

    def __init__(self, sam):
        super().__init__()
        pe = sam.prompt_encoder
        self.pe = pe
        self.dec = sam.mask_decoder
        # constant parts of the prompt: corner embeddings for labels 2 and 3, no mask input
        corner = torch.stack([pe.point_embeddings[2].weight[0], pe.point_embeddings[3].weight[0]])
        self.register_buffer("corner", corner.unsqueeze(0).detach().clone())  # [1, 2, 256]
        self.register_buffer("dense", pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
                             .expand(1, -1, *pe.image_embedding_size).detach().clone())
        self.register_buffer("image_pe", pe.get_dense_pe().detach().clone())

    def forward(self, embeddings: torch.Tensor, box: torch.Tensor):
        pts = box.reshape(1, 2, 2) + 0.5
        pts = pts / float(SAM_SIZE)
        sparse = self.pe.pe_layer._pe_encoding(pts) + self.corner
        masks, iou = self.dec.predict_masks(
            image_embeddings=embeddings,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=self.dense,
        )
        return masks[:, 0], iou[:, 0]


def _tinyvit_block_forward_4d(self, x):
    """TinyViTBlock.forward with the window partition and reverse written in tensors of rank 4 or
    less. The upstream 6D view/transpose lands on CPU in the Snapdragon HTP delegate (40 RESHAPE and
    20 TRANSPOSE nodes on the S24 in AI Hub). Same arithmetic, element for element."""
    import torch.nn.functional as F

    H, W = self.input_resolution
    B, L, C = x.shape
    res_x = x
    ws = self.window_size
    if H == ws and W == ws:
        x = self.attn(x)
    else:
        x = x.view(B, H, W, C)
        pad_b = (ws - H % ws) % ws
        pad_r = (ws - W % ws) % ws
        padding = pad_b > 0 or pad_r > 0
        if padding:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        pH, pW = H + pad_b, W + pad_r
        nH, nW = pH // ws, pW // ws
        # partition: (B, pH, pW, C) -> (B*nH, ws, nW, ws*C) -> (B*nH, nW, ws, ws*C) -> (B*nH*nW, ws*ws, C)
        x = x.reshape(B * nH, ws, nW, ws * C).transpose(1, 2).reshape(B * nH * nW, ws * ws, C)
        x = self.attn(x)
        # reverse: (B*nH*nW, ws*ws, C) -> (B*nH, nW, ws, ws*C) -> (B*nH, ws, nW, ws*C) -> (B, pH, pW, C)
        x = x.reshape(B * nH, nW, ws, ws * C).transpose(1, 2).reshape(B, pH, pW, C)
        if padding:
            x = x[:, :H, :W].contiguous()
        x = x.view(B, L, C)
    x = res_x + self.drop_path(x)
    x = x.transpose(1, 2).reshape(B, C, H, W)
    x = self.local_conv(x)
    x = x.view(B, C, L).transpose(1, 2)
    x = x + self.drop_path(self.mlp(x))
    return x


def load_mobilesam(checkpoint: str, device: str = "cpu", rank4: bool = False):
    """rank4=True swaps TinyViT's window partition for the rank 4 version (identical math)."""
    from mobile_sam import sam_model_registry

    sam = sam_model_registry["vit_t"](checkpoint=checkpoint)
    if rank4:
        import types

        from mobile_sam.modeling.tiny_vit_sam import TinyViTBlock

        for m in sam.image_encoder.modules():
            if isinstance(m, TinyViTBlock):
                m.forward = types.MethodType(_tinyvit_block_forward_4d, m)
    return sam.eval().to(device)
