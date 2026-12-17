# GitHub Releases 使用约定

分工：**git 管代码/文档/划分/标注；Releases 管交付大文件**（模型/ONNX/交接包）。
`dist/` 只是本地打包中转，不入 git。

## 首批 Release 清单

| tag | 附件 | 说明 |
|---|---|---|
| `heatmap-v1` | `dist/memo-heatmap-v1-handoff.zip`（30MB） | 热图模型交接包（App 侧当前在用） |
| `model-v1.5` | `dist/memo-model-v1.5-handoff.zip`（8MB） | v1.5 letterbox 管线交接包 |
| `model-v1.6` | （待打包） | rot0 重训权重，App 零改动纯权重替换，见 EXECUTION_REPORT_v1.6.md |

上传方式：GitHub 网页 → Releases → Draft a new release → 填 tag → 拖入 zip。
（装了 `gh` 后可用 `gh release create <tag> <zip> -t <标题> -n <说明>`。）

## checkpoint 保留策略

- 中间 checkpoint 只留本地（`models/checkpoints/`，已 ignore），训练告一段落即清理；
- 只有**交付/最终版本**打 zip 上 Releases，长期留档；
- 交接包打包脚本：`scripts/build_handoff.py`（与 onnx-handoff 流程配套）。
