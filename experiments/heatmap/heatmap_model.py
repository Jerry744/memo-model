"""
heatmap_model.py — HeatmapCornerNet: 空间热图角点模型 (单模型, 模型侧)

动机 (2026-10-04, 见同目录 PLAN.md):
v1.5 压平梯形的根因是 GAP 全局池化 —— 4 向旋转增广下形状幅值 (keystone/倾斜)
在 GAP 特征里不可解 (线性 R2~0, MLP R2~-0.05), fc 头均值回归成矩形。
热图输出把角点位置编码在"峰在哪里", 形状即输出几何本身, 不经全局向量瓶颈,
因此可同时保留 4 旋转增广 (旋转鲁棒) 与 keystone (保形), 外加独立 orientation 头。

输出契约 (与 CornerNet 对齐):
  - corners: 8-dim [x0,y0..x3,y3] 归一化, 角色序 ↖↗↙↘ (image-frame TL,TR,BL,BR)
  - orientation: 1-dim (0=horizontal, 1=vertical)

结构 (FPN-lite: 纯 8x8 深特征上采样锁峰慢, 融合 stride-16 浅层保空间精度):
  stem=MobileNetV2[:14] -> 16x16x96,  deep=MobileNetV2[14:] -> 8x8x1280
  lat1x1(->256) 融合: shallow + upsample(deep) -> 2x deconv -> 64x64x256
  hm_head  4ch 角点热图 logits   (weighted BCE, pos_weight=200; 高斯目标 radius=3)
  off_head 8ch 峰值亚像素偏移     (L1 @ GT 峰位)
  ori_head GAP->64->1             (0.3*BCE; 横竖是全局量, GAP 可学)
解码: 每通道 argmax 峰 + offset -> (px+dx)/64

损失配方实测 (2026-10-04 单批锁峰测试):
  CenterNet focal (bias -2.19 或 -4.6) 早期被 1.6 万负格梯度锁死 (hit 0.25 封顶);
  MSE-to-gaussian 塌缩到全零; pos_weight=2000 过冲; **weighted BCE pos_weight=200 收敛健康**。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

HM_SIZE = 64
RADIUS = 3
POS_WEIGHT = 200.0


class HeatmapCornerNet(nn.Module):
    def __init__(self, num_corners=4, pretrained=True):
        super().__init__()
        self.num_corners = num_corners
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        feats = models.mobilenet_v2(weights=weights).features
        self.stem = feats[:14]      # -> 16x16x96 (stride 16)
        self.deep = feats[14:]      # -> 8x8x1280 (stride 32)

        self.lat_deep = nn.Conv2d(1280, 256, 1)
        self.lat_shal = nn.Conv2d(96, 256, 1)

        def deconv(cin, cout):
            m = nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False)
            nn.init.normal_(m.weight, std=0.001)
            return m

        self.decoder = nn.Sequential(
            deconv(256, 256), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            deconv(256, 256), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )

        def head(n_out, final_bias=None):
            m = nn.Sequential(
                nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(128, n_out, 1),
            )
            nn.init.normal_(m[0].weight, std=0.001)
            nn.init.zeros_(m[0].bias)
            nn.init.normal_(m[2].weight, std=0.001)
            nn.init.zeros_(m[2].bias)
            if final_bias is not None:
                nn.init.constant_(m[2].bias, final_bias)
            return m

        self.hm_head = head(num_corners, final_bias=-2.19)      # 先验 p~0.1
        self.off_head = head(num_corners * 2)                   # (dx,dy) 各角
        self.ori_head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1),
        )

    def forward(self, x):
        s = self.stem(x)                       # 16x16x96
        d = self.deep(s)                       # 8x8x1280
        fused = self.lat_shal(s) + F.interpolate(
            self.lat_deep(d), size=s.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.decoder(fused)             # 64x64x256
        ori = self.ori_head(feat.mean(dim=(2, 3)))
        return {
            "heatmap": self.hm_head(feat),
            "offset": self.off_head(feat),
            "orientation": torch.sigmoid(ori),
        }


# ============================================================
# 目标渲染 / 解码 (与训练、评测共用, 保证口径一致)
# ============================================================
def render_targets(corners, hm_size=HM_SIZE, radius=RADIUS):
    """
    corners: (B,8) 归一化 -> 高斯热图 (B,4,H,W), GT 峰索引 (B,4), 偏移目标 (B,4,2)
    高斯按 CenterNet draw_gaussian: 中心格=1.0, max 融合; offset = 连续坐标 - 整数格。
    """
    B = corners.shape[0]
    H = W = hm_size
    xs = corners[:, 0::2] * W
    ys = corners[:, 1::2] * H
    ix = xs.long().clamp(0, W - 1)
    iy = ys.long().clamp(0, H - 1)
    off_gt = torch.stack([xs - ix.float(), ys - iy.float()], dim=-1)

    r = int(radius)
    sigma = radius / 3.0
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1),
                            indexing="ij")
    g = torch.exp(-(xx.float() ** 2 + yy.float() ** 2) / (2 * sigma * sigma))

    num_ch = corners.shape[1] // 2
    heat = torch.zeros(B, num_ch, H, W)
    for b in range(B):
        for c in range(num_ch):
            cx, cy = int(ix[b, c]), int(iy[b, c])
            x0, y0 = cx - r, cy - r
            gx0, gy0 = max(0, -x0), max(0, -y0)
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(W, x0 + 2 * r + 1), min(H, y0 + 2 * r + 1)
            patch = g[gy0:gy0 + (y1c - y0c), gx0:gx0 + (x1c - x0c)]
            heat[b, c, y0c:y1c, x0c:x1c] = torch.maximum(
                heat[b, c, y0c:y1c, x0c:x1c], patch)
    peak_idx = iy * W + ix
    return heat, peak_idx, off_gt


def heatmap_bce_loss(logits, gt_heat, pos_weight=POS_WEIGHT):
    """weighted BCE — focal/MSE 在本任务单批锁峰测试中失败, 见文件头实测记录"""
    return F.binary_cross_entropy_with_logits(
        logits, gt_heat,
        pos_weight=torch.tensor(pos_weight, device=logits.device))


def offset_loss(off_pred, off_gt, peak_idx):
    """仅在 GT 峰位取 L1: off_pred (B,8,H,W), off_gt (B,4,2)"""
    B, _, H, W = off_pred.shape
    off_flat = off_pred.view(B, 8, -1)
    losses = []
    for c in range(4):
        sel = peak_idx[:, c].view(B, 1, 1).expand(B, 2, 1)
        o = torch.gather(off_flat[:, 2 * c:2 * c + 2], 2, sel).squeeze(2)
        losses.append((o - off_gt[:, c]).abs())
    return torch.stack(losses, dim=1).mean()


@torch.no_grad()
def decode_corners(out, hm_size=HM_SIZE):
    """heatmap+offset -> (B,8) 归一化角点, 通道序 ↖↗↙↘"""
    hm = out["heatmap"].sigmoid()
    B, C, H, W = hm.shape
    idx = hm.view(B, C, -1).argmax(2)                 # (B,4)
    ys = (idx // W).float()
    xs = (idx % W).float()
    off_flat = out["offset"].view(B, 8, -1)
    offs = []
    for c in range(4):
        sel = idx[:, c].view(B, 1, 1).expand(B, 2, 1)
        offs.append(torch.gather(off_flat[:, 2 * c:2 * c + 2], 2, sel).squeeze(2))
    off = torch.stack(offs, dim=1)                    # (B,4,2)
    x = (xs + off[:, :, 0]) / W
    y = (ys + off[:, :, 1]) / H
    return torch.stack([x, y], dim=-1).view(B, 8).clamp(0, 1)
