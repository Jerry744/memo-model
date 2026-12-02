# MODEL_SPEC — memo coarse heatmap-v1 接口规格

本文档与 `code/inference.py` 共同构成移植规格；两者冲突时以 `inference.py` 为准（它是与训练/验证同源的实现）。所有数值以 `testdata/expected_outputs.json` 为黄金对照。

**与 v1.5 的关系**：预处理（§2）、后处理（§3）、坐标语义（§4）与 v1.5 规格**逐字相同**；仅 §1 模型 I/O 的内部实现变化（输出契约本身不变），新增附录 A（热图解码，已烘焙在图内，移植不需要，仅调试用）。

## 1. 模型 I/O

### 输入

| 名称 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `input` | (1, 3, 256, 256) | float32 | NCHW，RGB，值域 [0,1]（uint8 像素 /255） |

### 输出（主模型 `coarse_heatmap_v1.onnx`）

| 名称 | 形状 | 说明 |
|---|---|---|
| `corners` | (1, 8) | `[x0,y0,x1,y1,x2,y2,x3,y3]`，**letterbox 画布**归一化 [0,1]。语义为物理 [TL, TR, BL, BR] |
| `orientation` | (1, 1) | sigmoid；1=竖向（产品高≥宽），0=横向。可选消费 |

与 v1.5 输出契约逐字段一致。内部实现：模型先输出 4 张 64×64 角点热图 + 8 通道亚像素 offset，再在图内解码为 `corners`（附录 A）；`corners` 天然在 [0,1]（图内已 clamp），无需再激活。

### 原始三头（仅调试 `coarse_heatmap_v1_raw.onnx`）

| 名称 | 形状 | 说明 |
|---|---|---|
| `heatmap` | (1, 4, 64, 64) | 角点热图 logits，通道序 = ↖ ↗ ↙ ↘（即 TL, TR, BL, BR） |
| `offset` | (1, 8, 64, 64) | 峰值亚像素偏移；通道 2c=角 c 的 dx，2c+1=dy |
| `orientation` | (1, 1) | 同上 |

## 2. 预处理 (逐操作规格)

对输入图像 `img` 按顺序执行（**与 v1.5 相同**）：

1. **EXIF 转正**：按 EXIF Orientation 旋转/镜像到显示方向。此后所有坐标都相对这张转正后的图。
2. **RGB 化**。
3. **灰度增强**：
   - `gray = RGB( L(img) )`（灰度化后转回三通道）
   - `mean` = gray 的像素均值（标量；三通道相同）
   - `out = clamp((px - mean) * 1.3 + mean, 0, 255)`
4. **letterbox**：
   - `scale = min(256/w, 256/h)`（w,h 为转正后尺寸）
   - `content_w = max(1, round(w * scale))`，`content_h = max(1, round(h * scale))`
     **round 为 Python 语义（ties-to-even，四舍六入五成双）**，Dart 的 `.round()` 是 half-away-from-zero；仅当 `w*scale` 恰为 .5 时才可能不同，但请对齐（或用黄金向量验证）。
   - 内容双线性缩放到 `(content_w, content_h)`
   - 画布 256×256，填充色 **(0,0,0)**，内容居中粘贴：
     `pad_x = (256 - content_w) // 2`，`pad_y = (256 - content_h) // 2`（**整数除法**，向零取整）
5. **归一化**：`tensor = canvas / 255.0`，HWC→CHW，加 batch 维。

## 3. 后处理 (逐操作规格)

### 3.1 逆 letterbox

对模型输出的每一对 `(x_c, y_c)`（画布归一化）：

```
x_o = (x_c * 256 - pad_x) / content_w
y_o = (y_c * 256 - pad_y) / content_h
x_o = clamp(x_o, 0, 1)      y_o = clamp(y_o, 0, 1)
```

`(x_o, y_o)` 即 EXIF 转正后原图的归一化坐标。乘原图宽高得像素坐标。

### 3.2 物理顺序重排 (`reorder_corners_physical`)

输入 4 点（任意顺序），输出保证 [TL, TR, BL, BR]：

1. `cx, cy` = 4 点均值；
2. 按 `atan2(y - cy, x - cx)` **升序**循环排序得 `cyc[0..3]`（屏幕坐标 y 向下，数学角方向与此一致即可，关键是循环相邻）；
3. 对 e∈0..3：边 `(cyc[e], cyc[(e+1)%4])` 的中点 y 最小者为**顶边**（y 值最小 = 最靠上）；
4. 顶边两端点按 x 升序 → TL, TR；剩余两点 `cyc[(e+2)%4], cyc[(e+3)%4]` 按 x 升序 → BL, BR。

该操作只重排编号，不改点位；对已是物理顺序的输入为恒等。heatmap-v1 训练标签已按角色归一，正常输出即物理顺序；防御性保留。

### 3.3 推荐处理顺序

`模型输出 → 逆 letterbox → 物理重排 → 渲染多边形/写标注`（与 `inference.py` 一致）。

## 4. 坐标语义速查

| 阶段 | 坐标系 | 值域 |
|---|---|---|
| 模型输出 | letterbox 画布 | [0,1] |
| 逆 letterbox 后 | EXIF 转正后原图 | [0,1] |
| ×(W,H) 后 | EXIF 转正后原图像素 | [0,W]×[0,H] |

若 App 渲染到未转正的原始位图，需自行补偿 EXIF 变换；**建议在转正后的图上做一切事**。

## 5. 数值容差 (验收)

| 测试项 | 容差 | 说明 |
|---|---|---|
| 纯模型 (canvas PNG → `corners_canvas_raw`) | max abs < 1e-4 | 不同推理后端 (ORT/CPU vs 移动端 NPU) 允许到 1e-3 |
| 全管线 (原图 → `corners_px`) | 每点 ≤ 2 px | 双线性缩放实现差异 (PIL vs Dart) 会造成 ~0.5px 级抖动 |
| 顶/底宽比 (真实透视照片) | 0.9 – 1.1 | 本版保形；若又趋近 1.00 说明用错模型/管线有 bug |

## 6. 性能参考

letterbox_test (806 样本, L1 每坐标 ×256 口径): mean **0.49** / median **0.37** px，<20px 占 100%；四旋转桶 0.43–0.56 px。
keystone 斜率 +0.90（1=保形）；orientation 准确率 1.000。
模型 19.3 MB / opset 17 / ORT CPU 18.8 ms/帧（桌面 CPU 参考）。

## 附录 A. 热图解码（已烘焙进主模型图；移植不需要，调试用）

对 raw 模型的 `heatmap` (1,4,64,64) 与 `offset` (1,8,64,64)，通道 c ∈ {0..3}（↖↗↙↘）：

1. `m = sigmoid(heatmap[0, c])`（argmax 与对 logits 直接 argmax 等价，sigmoid 单调）；
2. `idx = argmax(m.reshape(4096))`，**并列时取展平序最小者**（先行后列：`idx = iy*64 + ix`）；
3. `iy = idx // 64`（整数除），`ix = idx % 64`；
4. `dx = offset[0, 2c, iy, ix]`，`dy = offset[0, 2c+1, iy, ix]`；
5. `x_c = (ix + dx) / 64`，`y_c = (iy + dy) / 64`，然后 `clamp` 到 [0,1]；
6. 拼接 `[x0,y0,x1,y1,x2,y2,x3,y3]` 即等价于主模型的 `corners` 输出（数值差 < 1e-5）。

`expected_outputs.json` 的 `heatmap_peaks` / `heatmap_offsets` 字段即步骤 2–4 的中间值。
