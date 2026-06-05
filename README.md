# ComfyUI-PromptGallery

Batch text-to-image generation + Qwen3-VL auto scoring + interactive HTML report management.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zl5747/ComfyUI-PromptGallery.git
pip install transformers
```

## Model Setup

Download a Qwen3-VL model to `ComfyUI/models/LLM/`:

```
ComfyUI/models/LLM/
└── Qwen3-VL-xxx/   # any Qwen3-VL variant
```

## Workflows

Two example workflows are provided in `workflows/` — drag and drop into ComfyUI.

| File | Description |
|------|-------------|
| `workflows/PromptGallery_Scoring.json` | Full pipeline with Qwen3-VL scoring |
| `workflows/PromptGallery_NoScore.json` | Simplified version without scoring |

![Scoring Workflow](assets/workflow_scoring.png)
![NoScore Workflow](assets/workflow_noscore.png)

## Nodes

| Node | Inputs | Outputs |
|------|--------|---------|
| **PromptListLoader** | prompts_text, repeat_count | prompt_list, index, seed |
| **Qwen3VLScore** | image, prompt, scoring_instruction | score, evaluation_detail |
| **ImageMetadataSaver** | image, score, prompt, index, seed, eval_detail | filepath |
| **ReportAndPack** | trigger, base_path, gen_report, pack_zip | zip_path |

## Prompt Format

```
cyberpunk female portrait, neon lights
<#4#> cyberpunk female portrait, neon lights
<#4#> cyberpunk female portrait, neon lights @seed:51793647114
```

- `<#N#>` sets prompt index (auto-increment if omitted)
- `@seed:N` fixes the seed (random if omitted)
- Empty lines and leading numbers (`1.` `2)`) are auto-stripped
- Duplicate lines are automatically removed

## Scoring Instruction Template

Paste into Qwen3VLScore's `scoring_instruction`:

```
You are a strict AI image quality evaluator. Score this image on the following dimensions, each 1-100.

=== Scoring Dimensions ===

1. Prompt Alignment: Check every element from the original prompt (subject, scene, action, style, lighting, color, composition) against the image. Deduct 10 points per irrelevant element present, 20 points per key element missing.

2. Composition & Layout: Is the subject well-placed? Is the frame balanced? Are visual leading lines clear? Is space used effectively? Chaotic composition ≤30, basic centered ≈50, well-designed ≥70.

3. Color & Lighting: Are colors harmonious? Is light direction consistent? Are shadows and highlights realistic? Does tone match the scene? Dirty colors or conflicting light sources ≤40.

4. Detail & Anatomy: Are hands/face/limbs natural and free of deformities? Are edges clean? Are textures convincing? Wrong finger count or distorted joints ≤30, blurry or merged edges ≤50.

5. Overall Aesthetics: Does the image have visual impact and artistic appeal? Is the style consistent? Does it meet the quality expected of its style? Bland 40-50, notable ≥70, stunning ≥90.

=== Rules ===
- Score each dimension independently. A strong dimension does not excuse a weak one.
- Do not go easy. Most AI-generated images score only 50-70 on detail/anatomy; very few reach 90+.
- Do not calculate a total. Output five dimension scores only.

Original prompt: "{prompt}"

Return JSON only:
{"prompt_alignment": XX, "composition": XX, "lighting_color": XX, "detail_anatomy": XX, "overall_aesthetics": XX, "comment": "one-sentence summary", "reverse_prompt": "describe the image purely from what you see, ignoring the original prompt", "suggested_prompt": "enhance missing elements or refine the original prompt", "improvement_advice": "identify weak points in the prompt and suggest fixes"}
```

## HTML Report

The report (`report.html`) is generated inside the `run_` folder alongside the images. Open it directly with a browser — no server needed.

![Report Overview](assets/report_overview.png)

### Image Viewer

- **Hover**: thumbnail zooms to 3x
- **Double-click**: fullscreen view
  - **Scroll wheel**: zoom 0.5x–5x, centered on cursor
  - **Drag**: pan around the zoomed image
  - **ESC** or click backdrop: exit fullscreen

![Hover Zoom](assets/hover_zoom.png)
![Fullscreen Zoom](assets/fullscreen_zoom.png)

### Delete Workflow

1. Click the **Delete** button on any image row → row becomes grayed out, button changes to "Undo"
2. Review your selections, click **Generate Delete Script** in the toolbar
3. A `delete.bat` file downloads — a confirmation dialog appears, click "OK" to lock the buttons as "Deleted"

> Deletion is a two-step process: marking in the report only marks visually. Run `delete.bat` to actually remove the files from disk.

### Rerun

Click **Rerun** on poorly-scored images, then click **Export Rerun Prompts** in the toolbar. Downloads a `retry_prompts.txt` with the original prompts (including any edits you made inline) in `<#N#> prompt` format. Paste this directly back into PromptListLoader to regenerate only the failed ones.

### Favorite

Click **Favorite** on good images, then click **Export Favorites** in the toolbar. Downloads a `favorite_prompts.txt` with prompts + seeds (`@seed:N`), so you can reproduce the exact same result later.

### Edit Prompt Inline

Click any prompt text in the details column to edit it directly. Edited prompts are included when you export rerun prompts.

### No Scoring Mode

If you skip Qwen3VLScore, the report still works — just shows prompts without scores.

![No Score Report](assets/report_noscore.png)

## Output Structure

```
output/
├── run_20260605_135659_1/
│   ├── 1-85-32516524158.png
│   ├── 1-88-51793647114.png
│   ├── manifest_135659.csv
│   └── report.html
├── pack_20260605_135700.zip
```
