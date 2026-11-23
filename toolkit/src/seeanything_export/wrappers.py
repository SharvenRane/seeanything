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


# ---------------------------------------------------------------- speed variants (2026-11-23)
#
# Byte pixels: the app feeds camera bytes straight in. The graph input is int8 NHWC holding
# (byte - 128), and the graph itself turns that into the 0..1 floats the wrapped module expects, so
# the phone writes 1 byte per channel instead of a 4 byte float and does no float math per pixel.
# The .io.json sidecar declares this input as int8 with scale 1/255 and zero point -128, which is the
# exact same mapping, so the app's generic int8 path (a 256 entry lookup table) packs it.

PIXEL_SCALE = 1.0 / 255.0
PIXEL_ZERO_POINT = -128


class BytePixels(nn.Module):
    """int8 NHWC (byte - 128) -> float 0..1 -> the wrapped image module."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, pixels: torch.Tensor):
        x = (pixels.to(torch.float32) + 128.0) * PIXEL_SCALE
        return self.inner(x)


MAX_BOXES = 4  # boxes per batched decoder call; unused rows are padded and their masks ignored


class SamBoxDecoderBatch(SamBoxDecoder):
    """MobileSAM box decoder for MAX_BOXES boxes in one call: embeddings [1, 256, 64, 64] written
    once, boxes [B, 4] -> mask_logits [B, 256, 256], iou [B]. SAM's predict_masks repeats the image
    embedding per prompt itself, so every row is the single box result."""

    def forward(self, embeddings: torch.Tensor, boxes: torch.Tensor):
        b = boxes.shape[0]
        pts = (boxes.reshape(b, 2, 2) + 0.5) / float(SAM_SIZE)
        sparse = self.pe.pe_layer._pe_encoding(pts) + self.corner
        masks, iou = self.dec.predict_masks(
            image_embeddings=embeddings,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=self.dense,
        )
        return masks[:, 0], iou[:, 0]


# EdgeTAM (facebookresearch/EdgeTAM, Apache 2.0 code and checkpoint) in image mode: the SAM 2 image
# predictor path with EdgeTAM's RepViT M1 backbone. Unlike SAM 1 the input is a plain squash resize to
# 1024 x 1024 (SAM2Transforms), normalised with the ImageNet mean and std, and box corners are given in
# that squashed 1024 frame. The low resolution masks [256, 256] cover the whole squashed frame.
#
#   encoder   pixels NHWC float [1, 1024, 1024, 3] in 0..1
#             -> image_embed [1, 256, 64, 64], high_res_0 [1, 32, 256, 256], high_res_1 [1, 64, 128, 128]
#   decoder   image_embed, high_res_0, high_res_1, boxes [B, 4] (x0, y0, x1, y1 in the squashed 1024 frame)
#             -> mask_logits [B, 256, 256], iou [B]

EDGETAM_MEAN = (0.485, 0.456, 0.406)
EDGETAM_STD = (0.229, 0.224, 0.225)


class EdgeTamEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        self.register_buffer("mean", torch.tensor(EDGETAM_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(EDGETAM_STD).view(1, 3, 1, 1))

    def forward(self, pixels: torch.Tensor):
        x = pixels.permute(0, 3, 1, 2)
        x = (x - self.mean) / self.std
        out = self.m.forward_image(x)  # also applies conv_s0 and conv_s1 to the two high res levels
        fpn = out["backbone_fpn"]
        emb = fpn[-1]
        if self.m.directly_add_no_mem_embed:
            emb = emb + self.m.no_mem_embed.reshape(1, -1, 1, 1)
        return emb, fpn[0], fpn[1]


class EdgeTamBoxDecoder(nn.Module):
    """Box prompts only, single mask output, same as SAM2ImagePredictor.predict(box=..., multimask_output=False).

    The prompt encoder's label lookups (corner labels 2 and 3, plus the padding point SAM 2 appends
    when no box tensor is given) are constants, so they are folded into buffers here; only the corner
    positional encoding depends on the input."""

    def __init__(self, model, dynamic: bool = True):
        super().__init__()
        pe = model.sam_prompt_encoder
        self.pe = pe
        self.dec = model.sam_mask_decoder
        # dynamic=False skips the stability based switch to a multimask output (data dependent selection
        # that the S24 QNN delegate failed to invoke) and always returns the single mask token output
        self.dynamic = dynamic
        const = torch.stack([pe.point_embeddings[2].weight[0], pe.point_embeddings[3].weight[0],
                             pe.not_a_point_embed.weight[0]])
        self.register_buffer("const", const.unsqueeze(0).detach().clone())  # [1, 3, 256]
        self.register_buffer("dense", pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
                             .expand(1, -1, *pe.image_embedding_size).detach().clone())
        self.register_buffer("image_pe", pe.get_dense_pe().detach().clone())
        self.size = float(pe.input_image_size[0])

    def forward(self, image_embed: torch.Tensor, high_res_0: torch.Tensor, high_res_1: torch.Tensor,
                boxes: torch.Tensor):
        b = boxes.shape[0]
        pts = (boxes.reshape(b, 2, 2) + 0.5) / self.size
        corner = self.pe.pe_layer._pe_encoding(pts)  # [B, 2, 256]
        pad = torch.zeros_like(corner[:, :1])  # the padding point's encoding is zeroed upstream
        sparse = torch.cat([corner, pad], dim=1) + self.const
        if not self.dynamic:
            masks, iou, _, _ = self.dec.predict_masks(
                image_embeddings=image_embed,
                image_pe=self.image_pe,
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=self.dense,
                repeat_image=True,
                high_res_features=[high_res_0, high_res_1],
            )
            return masks[:, 0], iou[:, 0]
        masks, iou, _, _ = self.dec(
            image_embeddings=image_embed,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=self.dense,
            multimask_output=False,
            repeat_image=True,
            high_res_features=[high_res_0, high_res_1],
        )
        return masks[:, 0], iou[:, 0]


def load_edgetam(repo: str, device: str = "cpu"):
    """EdgeTAM from a clone of facebookresearch/EdgeTAM (its sam2 package plus checkpoints/edgetam.pt).
    build_sam2's default overrides turn on dynamic multimask via stability, as the image predictor uses."""
    import sys

    if repo not in sys.path:
        sys.path.insert(0, repo)
    from sam2.build_sam import build_sam2

    return build_sam2("configs/edgetam.yaml", f"{repo}/checkpoints/edgetam.pt", device=device).eval()
