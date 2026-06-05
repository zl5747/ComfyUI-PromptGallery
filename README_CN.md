# ComfyUI-PromptGallery（提示词画廊）

批量文生图 + Qwen3-VL 自动评分 + 交互式 HTML 报告管理。

B站视频教程：https://space.bilibili.com/500465136

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zl5747/ComfyUI-PromptGallery.git
pip install transformers
```

## 模型安装

下载 Qwen3-VL 模型到 `ComfyUI/models/LLM/`：

```
ComfyUI/models/LLM/
└── Qwen3-VL-xxx/   # 任意 Qwen3-VL 变体
```

## 示例工作流

`workflows/` 目录下有两个示例工作流，拖入 ComfyUI 即可使用。

| 文件 | 说明 |
|------|------|
| `workflows/PromptGallery_Scoring.json` | 完整流程，含 Qwen3-VL 评分 |
| `workflows/PromptGallery_NoScore.json` | 简化版，不含评分 |

![带评分工作流](assets/workflow_scoring.png)
![无评分工作流](assets/workflow_noscore.png)

## 4 个节点

| 节点 | 中文名 | 输入 | 输出 |
|------|--------|------|------|
| **PromptListLoader** | 提示词列表加载器 | prompts_text, repeat_count | 提示词列表, index, seed |
| **Qwen3VLScore** | Qwen3-VL 评分 | image, prompt, scoring_instruction | score, evaluation_detail |
| **ImageMetadataSaver** | 图片与元数据保存 | image, score, prompt, index, seed, eval_detail | filepath |
| **ReportAndPack** | HTML 报告与打包 | trigger, base_path, gen_report, pack_zip | zip_path |

## 提示词格式

```
赛博朋克风格女性半身像，霓虹灯光
<#4#> 赛博朋克风格女性半身像，霓虹灯光
<#4#> 赛博朋克风格女性半身像 @seed:51793647114
```

- `<#N#>` 指定序号，不写则自动递增
- `@seed:N` 固定种子，不写则随机
- 空行自动跳过，行首编号自动去除
- 重复行自动剔除

## 评分指令模板

粘贴到 Qwen3VLScore 的 `scoring_instruction`：

```
请从以下维度对这张 AI 生成图片打分（1-100 分）。

原始提示词：{prompt}

1. 提示词匹配度（1-100）
2. 构图与布局（1-100）
3. 色彩与光影（1-100）
4. 细节与解剖（1-100）
5. 整体美学（1-100）

只返回 JSON：
{"提示词匹配度": X, "构图布局": X, "色彩光影": X, "细节解剖": X, "整体美学": X, "评语": "...", "反推提示词": "...", "建议提示词": "...", "改进意见": "..."}
```

## HTML 报告

报告文件 `report.html` 生成在 `run_` 文件夹里，和图片放在一起。直接用浏览器打开就能用，不需要服务器。

![报告总览](assets/report_overview.png)

### 图片查看

- **鼠标悬停**：缩略图放大 3 倍
- **双击**：全屏查看
  - **滚轮**：以鼠标位置为中心缩放，0.5 倍到 5 倍
  - **拖拽**：按住鼠标拖拽移动
  - **ESC** 或点背景：退出全屏

![悬停放大](assets/hover_zoom.png)
![全屏查看](assets/fullscreen_zoom.png)

### 删除流程

1. 点击某张图片的「删除」按钮 → 行变灰色，按钮变为「撤销」
2. 检查没问题后，点击顶部的「生成删除脚本」
3. 下载 `delete.bat` 后会弹窗确认，点击「确定」后按钮锁定显示「已删除」

> 删除分两步：报告里标记只是视觉效果，运行 `delete.bat` 后才真正从磁盘删除文件。

### 重新生成

对评分低的图片点「重新生成」标记，然后点顶部的「导出重生成提示词」。会下载一个 `retry_prompts.txt`，里面是你标记要重生成的那些图片的原始提示词（包含你手动编辑过的内容），格式为 `<#序号#> 提示词`。直接复制粘贴回 PromptListLoader 就能只重新跑那些翻车的。

### 收藏

对满意的图片点「收藏」标记，然后点顶部的「导出收藏提示词」。会下载 `favorite_prompts.txt`，里面是提示词 + 种子（`@seed:数字`），下次用同样的提示词和种子就能复现出一模一样的图。

### 在线编辑提示词

直接点击详情栏里的提示词文本就能修改。修改后的内容在导出重生成提示词时会带上。

### 无评分模式

如果不接 Qwen3VLScore 节点，报告依然可以生成，只是不显示评分。

![无评分报告](assets/report_noscore.png)

## 输出文件结构

```
output/
├── run_20260605_135659_1/
│   ├── 1-85-32516524158.png
│   ├── 1-88-51793647114.png
│   ├── manifest_135659.csv
│   └── report.html
├── pack_20260605_135700.zip
```
