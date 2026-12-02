"""
transformer_model.py — HeatmapCornerNet-T: 瓶颈 MHSA 增强版 HeatmapCornerNet

理论分析见同目录 PLAN.md。在 heatmap-v1 (experiments/heatmap/heatmap_model.py) 基础上,
唯一改动 = 在 FPN 融合特征进入 deconv 解码前插入 N 个 Pre-LN Transformer encoder block
(8x8=64 token, learnable 2D pos emb)。输出契约/损失/解码与 heatmap-v1 完全一致。

变体 (参数进文件名, 教训见 memory):
  T1  : num_blocks=2, decoder 256   (+1.07M 参数, +22% 体积)  -> coarse_best_ht_t1.pth
  T1s : num_blocks=2, decoder 192  (体积中性, MACs 反降)       -> coarse_best_ht_t1s.pth
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "heatmap"))

from heatmap_model import (HeatmapCornerNet, decode_corners,  # noqa: E402,F401
                           heatmap_bce_loss, offset_loss, render_targets)


class TransformerBlock(nn.Module):
    """Pre-LN encoder block: LN->MHSA->res, LN->FFN(2x,GELU)->res"""

    def __init__(self, dim=256, heads=4, ffn_ratio=2, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):                      # x: (B, N, C)
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class HeatmapCornerNetT(HeatmapCornerNet):
    def __init__(self, num_corners=4, pretrained=True, num_blocks=2, feat_dim=256):
        super().__init__(num_corners=num_corners, pretrained=pretrained)
        self.num_blocks = num_blocks
        self.pos_emb = nn.Parameter(torch.zeros(1, 64, feat_dim))  # 8x8 网格
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(feat_dim) for _ in range(num_blocks))
        self.post_norm = nn.LayerNorm(feat_dim)

    def forward(self, x):
        s = self.stem(x)                       # 16x16x96
        d = self.deep(s)                       # 8x8x1280
        # --- 瓶颈注意力: deep 分支 8x8=64 token (PLAN.md §3 成本模型) ---
        dl = self.lat_deep(d)                  # B,C,8,8
        B, C, H, W = dl.shape
        tok = dl.flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            tok = blk(tok)
        dl = self.post_norm(tok).transpose(1, 2).view(B, C, H, W)
        fused = self.lat_shal(s) + F.interpolate(
            dl, size=s.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.decoder(fused)             # 64x64x256
        ori = self.ori_head(feat.mean(dim=(2, 3)))
        return {
            "heatmap": self.hm_head(feat),
            "offset": self.off_head(feat),
            "orientation": torch.sigmoid(ori),
        }


def build_variant(variant: str, pretrained=True) -> HeatmapCornerNetT:
    """T1 = blocks2/dec256  T1s = blocks2/dec192 (复用基类结构, 仅换宽度参数)"""
    if variant == "T1":
        return HeatmapCornerNetT(4, pretrained, num_blocks=2, feat_dim=256)
    if variant == "T1s":
        m = HeatmapCornerNetT(4, pretrained, num_blocks=2, feat_dim=192)
        _narrow_decoder(m, 192)
        return m
    raise ValueError(f"unknown variant {variant}")


def _narrow_decoder(m: HeatmapCornerNetT, dim: int):
    """decoder/heads 宽度 256->dim (体积中性对冲, 见 PLAN.md §4)"""
    m.lat_deep = nn.Conv2d(1280, dim, 1)
    m.lat_shal = nn.Conv2d(96, dim, 1)

    def deconv(cin, cout):
        d = nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False)
        nn.init.normal_(d.weight, std=0.001)
        return d

    m.decoder = nn.Sequential(
        deconv(dim, dim), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
        deconv(dim, dim), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
    )

    def head(n_out, final_bias=None):
        h = nn.Sequential(
            nn.Conv2d(dim, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, n_out, 1),
        )
        nn.init.normal_(h[0].weight, std=0.001)
        nn.init.zeros_(h[0].bias)
        nn.init.normal_(h[2].weight, std=0.001)
        nn.init.zeros_(h[2].bias)
        if final_bias is not None:
            nn.init.constant_(h[2].bias, final_bias)
        return h

    m.hm_head = head(4, final_bias=-2.19)
    m.off_head = head(8)
    m.ori_head = nn.Sequential(
        nn.Linear(dim, 64), nn.ReLU(inplace=True), nn.Linear(64, 1),
    )
