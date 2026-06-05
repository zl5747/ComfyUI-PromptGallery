import os
import json
import glob
import re
import random
import zipfile
import shutil
from datetime import datetime
import torch
import numpy as np
from PIL import Image


# ============================================================
# Global model cache
# ============================================================
_vl_model = None
_vl_processor = None
_current_model_path = None


def _detect_attention_backend(choice="Auto"):
    """Detect attention acceleration backend. Returns (attn_implementation, display_name)"""
    if choice == "None (no acceleration)":
        return None, "Default"

    if choice == "Auto":
        try:
            import flash_attn
            return "flash_attention_2", "Flash Attention 2"
        except ImportError:
            pass
        major, minor = map(int, torch.__version__.split(".")[:2])
        if major >= 2:
            return "sdpa", "PyTorch SDPA"
        return None, "Default"

    if choice == "Flash Attention 2":
        try:
            import flash_attn
            return "flash_attention_2", "Flash Attention 2"
        except ImportError:
            raise ImportError("flash-attn not installed. Run: pip install flash-attn, or choose Auto/None")
    elif choice == "PyTorch SDPA":
        return "sdpa", "PyTorch SDPA"

    return None, "Default"


def _safe_int(v, default=0):
    try:
        return int(v)
    except (ValueError, TypeError):
        return default


def _h(s):
    """HTML escape to prevent special characters from breaking the page"""
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


# ============================================================
# 1. Prompt List Loader
# ============================================================
class PromptListLoader:
    """Paste prompts directly, one per line. Each line can repeat N times."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "prompts_text": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Paste prompts here, one per line"
                }),
                "repeat_count": ("INT", {
                    "default": 5,
                    "min": 1,
                    "max": 100,
                    "display": "Images per prompt"
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("prompt_list", "prompt_index", "seed_list")
    OUTPUT_IS_LIST = (True, True, True)
    FUNCTION = "load"
    CATEGORY = "PromptGallery"

    def load(self, prompts_text, repeat_count):
        lines = [line.strip() for line in prompts_text.split("\n") if line.strip()]

        # Dedup: remove duplicate lines (same text + same seed), keep first occurrence
        seen_lines = set()
        deduped_lines = []
        dup_count = 0
        for line in lines:
            line_key = line.lower().strip()
            if line_key in seen_lines:
                dup_count += 1
                continue
            seen_lines.add(line_key)
            deduped_lines.append(line)

        prompts, p_indices, seeds = [], [], []
        auto_idx = 1
        seen_indices = set()

        for line in deduped_lines:
            m = re.match(r'^<#(\d+)#>\s*(.*)', line)
            if m:
                idx = int(m.group(1))
                text = m.group(2).strip()
            else:
                while auto_idx in seen_indices:
                    auto_idx += 1
                idx = auto_idx
                text = line
                auto_idx += 1

            # Parse @seed:N suffix (used by favorites export)
            fixed_seed = None
            sm = re.search(r'\s*@seed:(\d+)\s*$', text)
            if sm:
                fixed_seed = int(sm.group(1))
                text = text[:sm.start()].strip()

            # Remove leading number prefix (e.g. "1.", "1) ", "1）")
            text = re.sub(r'^\d+[、)）]\s*', '', text)

            seen_indices.add(idx)
            for _ in range(repeat_count):
                prompts.append(text)
                p_indices.append(idx)
                seeds.append(fixed_seed if fixed_seed is not None else random.randint(1, 99999999999))

        suffix = f", {dup_count} duplicate lines removed" if dup_count else ""
        print(f"[PromptListLoader] {len(deduped_lines)} prompts x {repeat_count} = {len(prompts)} generations{suffix}")
        return (prompts, p_indices, seeds)


# ============================================================
# 2. Qwen3-VL Scorer
# ============================================================
class Qwen3VLScore:
    """
    Load Qwen3-VL locally. Input: image + prompt.
    Output: score (INT) + evaluation_detail (STRING).
    Scoring instruction is fully customizable, use {prompt} to reference original prompt.
    Models are auto-discovered from ComfyUI/models/LLM/.
    """

    @classmethod
    def _get_llm_models_dir(cls):
        """Get models/LLM directory path"""
        try:
            from folder_paths import get_folder_paths
            folders = get_folder_paths("LLM")
            if folders:
                return folders[0]
        except Exception:
            pass
        return os.path.join(os.path.dirname(__file__), "..", "..", "models", "LLM")

    @classmethod
    def _list_models(cls):
        """Scan subdirectories under models/LLM/ as available models"""
        models_dir = cls._get_llm_models_dir()
        if not os.path.isdir(models_dir):
            return []
        models = []
        for name in sorted(os.listdir(models_dir)):
            full = os.path.join(models_dir, name)
            if os.path.isdir(full):
                models.append(name)
        return models

    @classmethod
    def _get_model_path(cls, model_name):
        """Construct full model path from model name"""
        return os.path.join(cls._get_llm_models_dir(), model_name)

    @classmethod
    def INPUT_TYPES(s):
        models = s._list_models()
        if not models:
            models = ["Qwen3-VL-4B-Instruct"]
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Original prompt (use {prompt} in scoring instruction)"
                }),
                "scoring_instruction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Scoring instruction for Qwen3-VL. Must require JSON output with scoring dimensions."
                }),
                "model_name": (models,),
                "attention_backend": (["Auto", "Flash Attention 2", "PyTorch SDPA", "None (no acceleration)"],),
                "max_new_tokens": ("INT", {"default": 1024, "min": 64, "max": 4096}),
            }
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("score", "evaluation_detail")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "score_image"
    CATEGORY = "PromptGallery"

    def score_image(self, image, prompt, scoring_instruction, model_name, attention_backend, max_new_tokens):
        model_path = self._get_model_path(model_name)
        global _vl_model, _vl_processor, _current_model_path

        if _vl_model is None or _current_model_path != model_path:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            print(f"[Qwen3VLScore] Loading model: {model_path}")

            attn_impl, attn_name = _detect_attention_backend(attention_backend)
            print(f"[Qwen3VLScore] Attention backend: {attn_name}")

            load_kwargs = dict(
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            if attn_impl:
                load_kwargs["attn_implementation"] = attn_impl

            _vl_model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                **load_kwargs,
            )
            _vl_processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            _current_model_path = model_path
            print(f"[Qwen3VLScore] Model ready, device: {_vl_model.device}")

        # Process batch: score each image one by one
        B = image.shape[0]
        scores = []
        evaluation_details = []

        for i in range(B):
            img_np = image[i].cpu().numpy()
            img_np = (img_np * 255).astype(np.uint8)
            pil = Image.fromarray(img_np)

            # Use user's custom scoring instruction, replace {prompt} with original prompt
            if scoring_instruction.strip():
                scoring_prompt = scoring_instruction.replace("{prompt}", prompt)
            else:
                # Default fallback instruction
                scoring_prompt = f"""Please score this image and reverse-engineer the prompt.

Dimensions (1-10): composition, lighting/color, detail, aesthetics.
If original prompt "{prompt}" is not empty, add "prompt_alignment" dimension.

Return strict JSON:
{{"total": overall score (average rounded to integer), "detail": "evaluation details"}}"""

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": scoring_prompt},
                ],
            }]

            text = _vl_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = _vl_processor(text=[text], images=[pil], return_tensors="pt").to(_vl_model.device)

            with torch.no_grad():
                generated_ids = _vl_model.generate(**inputs, max_new_tokens=max_new_tokens)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = _vl_processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # --- Parse ---
            score = 5
            detail = output_text.strip()
            try:
                js = output_text[output_text.find("{"):output_text.rfind("}") + 1]
                result = json.loads(js)
                result["_raw"] = output_text.strip()
                result["original_prompt"] = prompt
                # Look for reverse prompt field
                for rk in ["reverse_prompt", "反推提示词", "reversed", "反推", "revised_prompt"]:
                    if rk in result:
                        result["reverse_prompt"] = result.pop(rk)

                # --- Auto-calculate total score from sub-dimensions ---
                _meta_keys = {"total", "_raw", "original_prompt", "reverse_prompt", "反推提示词", "detail", "评语", "总体评价", "原始提示词"}
                dim_scores = []
                for k, v in result.items():
                    if k in _meta_keys or k.startswith("_"):
                        continue
                    if isinstance(v, (int, float)):
                        dim_scores.append(float(v))

                if len(dim_scores) >= 2:
                    avg = sum(dim_scores) / len(dim_scores)
                    # Scale 0-10 range to 0-100
                    if max(dim_scores) <= 10:
                        avg *= 10
                    score = int(round(avg))
                else:
                    score = int(round(result.get("total", 5)))

                detail = json.dumps(result, ensure_ascii=False, indent=2)
            except (json.JSONDecodeError, ValueError, KeyError):
                detail = output_text.strip()
                m = re.search(r'"total"\s*:\s*(\d+)', output_text)
                if m:
                    score = int(m.group(1))

            scores.append(score)
            evaluation_details.append(detail)
            print(f"[Qwen3VLScore] [{i+1}/{B}] score={score}")

        # Return lists; OUTPUT_IS_LIST ensures downstream receives individual items
        return (scores, evaluation_details)

    @classmethod
    def unload_model(cls):
        global _vl_model, _vl_processor, _current_model_path
        if _vl_model is not None:
            print("[Qwen3VLScore] Unloading model...")
            del _vl_model, _vl_processor
            _vl_model = _vl_processor = _current_model_path = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()


# ============================================================
# 3. Image & Metadata Saver (flat folder)
# ============================================================
_manifest_paths = {}
_run_dirs = {}
_current_batch_id = None
_batch_counter = 0

class ImageMetadataSaver:
    """Save images to a flat folder. Filename: index-score-seed.png. Seed can come from random seed node."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "score": ("INT", {"default": 0, "min": 0, "max": 100}),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Connect to PromptListLoader prompt_list output (for showing prompts without Qwen3VL)"
                }),
                "prompt_index": ("INT", {"default": 1, "min": 1, "max": 99999}),
                "evaluation_detail": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Connect to Qwen3VLScore evaluation_detail output"
                }),
                "base_path": ("STRING", {"default": "output"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 99999999999, "forceInput": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "save_by_score"
    CATEGORY = "PromptGallery"
    OUTPUT_NODE = True

    def save_by_score(self, image, score, prompt, prompt_index, evaluation_detail, base_path, seed):
        global _manifest_paths, _run_dirs, _current_batch_id, _batch_counter

        # Use batch ID to ensure all calls in the same run use the same run_dir
        if _current_batch_id is None:
            # First call, create new batch ID
            _batch_counter += 1
            _current_batch_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_batch_counter}"

        # Auto-create run timestamp subfolder
        if base_path not in _run_dirs:
            _run_dirs[base_path] = os.path.join(base_path, f"run_{_current_batch_id}")
        run_dir = _run_dirs[base_path]
        os.makedirs(run_dir, exist_ok=True)

        if seed > 0:
            filename = f"{prompt_index}-{score}-{seed}.png"
        else:
            filename = f"{prompt_index}-{score}.png"

        filepath = os.path.join(run_dir, filename)

        # Handle different image dimensions: 2D(grayscale), 3D(HWC), 4D(BHWC)
        if len(image.shape) == 4:
            img_np = image[0].cpu().numpy()
        else:
            img_np = image.cpu().numpy()
        img_np = (img_np * 255).astype(np.uint8)
        Image.fromarray(img_np).save(filepath)

        # CSV: stored in current run's subfolder
        csv_key = run_dir
        if csv_key not in _manifest_paths:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            _manifest_paths[csv_key] = os.path.join(run_dir, f"manifest_{ts}.csv")
            with open(_manifest_paths[csv_key], "w", encoding="utf-8") as f:
                f.write("prompt_index,score,seed,filename,evaluation_detail,prompt\n")

        escaped_detail = evaluation_detail.replace('"', '""')
        escaped_prompt = prompt.replace('"', '""')
        with open(_manifest_paths[csv_key], "a", encoding="utf-8") as f:
            f.write(f'{prompt_index},{score},{seed},{filename},"{escaped_detail}","{escaped_prompt}"\n')

        seed_str = f"seed={seed}" if seed > 0 else ""
        print(f"[ImageMetadataSaver] {filename} {seed_str}")
        return (filepath,)


# ============================================================
# 4. HTML Report & Pack (runs after ImageMetadataSaver completes)
# ============================================================
class ReportAndPack:
    """Pack base_path directory into ZIP, optionally delete source files. Place after ImageMetadataSaver."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "base_path": ("STRING", {"default": "output"}),
                "gen_report": ("BOOLEAN", {"default": True, "label": "Generate HTML Report"}),
                "pack_zip": ("BOOLEAN", {"default": True, "label": "Pack ZIP"}),
                "delete_after_pack": ("BOOLEAN", {"default": False, "label": "Delete source files after pack"}),
                "trigger": ("STRING", {"default": "", "forceInput": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("zip_path",)
    FUNCTION = "pack"
    CATEGORY = "PromptGallery"
    OUTPUT_NODE = True
    INPUT_IS_LIST = (False, False, False, False, True)

    def pack(self, base_path, gen_report, pack_zip, delete_after_pack, trigger):
        # Compatible with INPUT_IS_LIST potentially passing list or scalar
        if isinstance(base_path, list):
            base_path = base_path[0] if base_path else ""
        if isinstance(gen_report, list):
            gen_report = gen_report[0] if gen_report else True
        if isinstance(pack_zip, list):
            pack_zip = pack_zip[0] if pack_zip else True
        if isinstance(delete_after_pack, list):
            delete_after_pack = delete_after_pack[0] if delete_after_pack else False

        if not os.path.isdir(base_path):
            print(f"[ReportAndPack] Directory not found: {base_path}")
            return ("",)

        # Auto-find latest run_ subfolder
        run_dir = self._find_run_dir(base_path)

        # Generate HTML report
        if gen_report and run_dir:
            self._generate_report(run_dir)

        zip_path = ""
        if pack_zip and run_dir:
            # Pack
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_path = os.path.join(base_path, f"pack_{ts}.zip")

            zipped_files = []
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, dirs, files in os.walk(run_dir):
                    for f in files:
                        fp = os.path.join(root, f)
                        zf.write(fp, os.path.relpath(fp, base_path))
                        zipped_files.append(fp)

            zip_size = os.path.getsize(zip_path) / (1024 * 1024)
            print(f"[ReportAndPack] Pack complete: {zip_path} ({zip_size:.1f} MB)")

        if delete_after_pack and run_dir:
            shutil.rmtree(run_dir)
            print(f"[ReportAndPack] Deleted run directory: {run_dir}")

        # Reset batch state for next run
        global _current_batch_id, _run_dirs, _manifest_paths
        _current_batch_id = None
        _run_dirs = {}
        _manifest_paths = {}

        return (zip_path,)

    def _generate_report(self, base_path):
        """Generate HTML report with thumbnails"""
        import csv
        csv_files = sorted(glob.glob(os.path.join(base_path, "manifest_*.csv")), reverse=True)
        if not csv_files:
            print("[ReportAndPack] No manifest CSV found, skipping report")
            return

        csv_path = csv_files[0]
        rows = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

        if not rows:
            return

        # Compatible with different CSV formats: prefer prompt_index, then prompt
        _sort_key_col = "prompt_index" if "prompt_index" in rows[0] else ("prompt" if "prompt" in rows[0] else None)
        if _sort_key_col is None:
            print("[ReportAndPack] CSV missing sort column, skipping sort")
            sorted_rows = rows
        else:
            sorted_rows = sorted(rows, key=lambda x: (_safe_int(x.get(_sort_key_col, 0)), _safe_int(x.get("seed", 0))))
        row_data_js = []
        table_rows_html = []

        for idx, r in enumerate(sorted_rows):
            score = _safe_int(r.get("score", 5), 5)
            if score >= 80:
                sc = "score-high"
            elif score >= 60:
                sc = "score-mid"
            else:
                sc = "score-low"
            detail = r.get("evaluation_detail", "")
            dims_html = ""
            comment = detail[:100]
            orig_prompt = ""
            reverse_prompt = ""
            suggested_prompt = ""
            improvement_advice = ""
            try:
                j = json.loads(detail)
                comment = j.get("评语", j.get("comment", j.get("detail", detail[:100])))
                orig_prompt = j.get("original_prompt", j.get("原始提示词", ""))
                reverse_prompt = j.get("reverse_prompt", j.get("反推提示词", ""))
                suggested_prompt = j.get("suggested_prompt", j.get("建议提示词", ""))
                improvement_advice = j.get("improvement_advice", j.get("改进意见", ""))
                dims = []
                for k in ["提示词匹配度", "构图布局", "色彩光影", "细节解剖", "整体美学",
                          "prompt_alignment", "composition", "lighting_color", "detail_anatomy",
                          "overall_aesthetics"]:
                    if k in j:
                        dims.append(f"{k}={j[k]}")
                if dims:
                    dims_html = "<br>".join(dims)
            except Exception:
                pass

            # Fallback to CSV prompt field when no Qwen3VL
            if not orig_prompt:
                orig_prompt = r.get("prompt", "")

            extra_cells = ""
            if orig_prompt:
                ep = orig_prompt.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                extra_cells += '<br><span style="color:#e94560">Original Prompt (editable):</span><br><span class="editable-prompt" id="prompt-text-' + str(idx) + '" contenteditable="true" style="color:#ccc;font-size:11px;display:inline-block;padding:2px 4px;border:1px dashed #555;border-radius:3px;min-width:150px;background:#1a1a3e">' + ep + '</span>'
            if reverse_prompt:
                extra_cells += '<br><span style="color:#f39c12">Reverse Prompt:</span><br><span style="color:#ccc;font-size:11px">' + _h(reverse_prompt) + '</span>'
            if improvement_advice:
                extra_cells += '<br><span style="color:#e67e22">Improvement:</span><br><span style="color:#ccc;font-size:11px">' + _h(improvement_advice) + '</span>'
            if suggested_prompt:
                sp = suggested_prompt.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                extra_cells += '<br><span style="color:#2ecc71">Suggested Prompt:</span><br><span class="suggested-prompt" style="color:#ccc;font-size:11px">' + sp + '</span>'

            row_data_js.append(json.dumps({
                "filename": r.get("filename", ""),
                "orig_prompt": orig_prompt,
                "suggested_prompt": suggested_prompt,
                "improvement_advice": improvement_advice,
                "prompt_index": _safe_int(r.get("prompt_index", 0)),
                "seed": _safe_int(r.get("seed", 0)),
                "score": score,
            }, ensure_ascii=False))

            table_rows_html.append("""<tr id="row-""" + str(idx) + """">
<td class="col-idx">""" + str(r.get('prompt_index', '')) + """</td>
<td class="col-seed">""" + str(r.get('seed', '')) + """</td>
<td class="col-img"><img src=\"""" + r.get('filename', '') + """\" loading="lazy" ondblclick="openZoom(this.src)"></td>
<td class="score """ + sc + """">""" + str(score) + """</td>
<td class="col-act"><button class="btn-del" id="del-btn-""" + str(idx) + """" onclick="toggleDelete(""" + str(idx) + """)">Delete</button><br><button class="btn-rerun" id="rr-btn-""" + str(idx) + """" onclick="toggleRerun(""" + str(idx) + """)">Rerun</button><br><button class="btn-fav" id="fv-btn-""" + str(idx) + """" onclick="toggleFavorite(""" + str(idx) + """)">Favorite</button></td>
<td class="detail">""" + _h(comment) + """<br><span style="color:#888">""" + dims_html + """</span>""" + extra_cells + """</td>
</tr>""")

        html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Scoring Report</title>
<style>
body{font-family:Arial,sans-serif;background:#1a1a2e;color:#eee;padding:20px;margin:0;overflow:hidden;height:100vh;box-sizing:border-box}
h1{text-align:center;color:#e94560;margin:0 0 12px 0;font-size:22px}
.toolbar{display:flex;justify-content:center;align-items:center;gap:12px;margin:0 0 12px 0;flex-wrap:wrap}
.toolbar button{display:inline-block;padding:8px 18px;border-radius:6px;text-decoration:none;font-size:13px;font-weight:bold;transition:opacity .2s;cursor:pointer}
.toolbar button:hover{opacity:.85}
.btn-del{background:transparent;color:#e74c3c;border:1px solid #e74c3c;font-size:11px;padding:3px 8px;border-radius:4px;cursor:pointer;white-space:nowrap}
.btn-del:hover{background:#e74c3c;color:#fff}
.btn-rerun{background:transparent;color:#f39c12;border:1px solid #f39c12;font-size:10px;padding:2px 6px;border-radius:3px;cursor:pointer;white-space:nowrap;margin-top:3px}
.btn-rerun-on{background:#f39c12;color:#fff}
.btn-fav{background:transparent;color:#ffd700;border:1px solid #ffd700;font-size:10px;padding:2px 6px;border-radius:3px;cursor:pointer;white-space:nowrap;margin-top:3px}
.btn-fav-on{background:#ffd700;color:#1a1a2e}
.btn-script{background:#0f3460;color:#f39c12;border:1px solid #f39c12}
.btn-retry{background:#0f3460;color:#2ecc71;border:1px solid #2ecc71}
.btn-fav-export{background:#0f3460;color:#ffd700;border:1px solid #ffd700}
.btn-suggest{background:#0f3460;color:#2ecc71;border:1px solid #2ecc71}
.scroll-wrap{overflow:auto;border-radius:4px;border:1px solid #0f3460;height:calc(100vh - 140px)}
table{table-layout:fixed;width:1200px;border-collapse:collapse}
th{background:#16213e;padding:8px 6px;font-size:13px;position:sticky;top:0;z-index:1;white-space:nowrap}
td{padding:6px;border-bottom:1px solid #0f3460;vertical-align:top;font-size:12px}
tr:not(:first-child){height:180px}
tr.deleted{opacity:.3}
tr.deleted img{filter:grayscale(1)}
.col-idx{width:50px;text-align:center}
.col-seed{width:90px;text-align:center;font-size:11px}
.col-img{width:200px}
.col-act{width:85px;text-align:left;padding-left:4px}
.col-img img{width:180px;height:110px;object-fit:contain;border-radius:4px;cursor:pointer;display:block;transition:transform .2s}
.col-img img:hover{transform:scale(3);z-index:10;position:relative}
.zoom-overlay{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.9);z-index:10000;cursor:zoom-out}
.zoom-overlay.active{display:block}
.zoom-img{position:fixed;max-width:80vw;max-height:90vh;object-fit:contain;z-index:10001;border-radius:8px;box-shadow:0 0 30px rgba(255,255,255,0.3);top:50%;left:50%;transform:translate(-50%, -50%)}
.score{font-weight:bold;font-size:16px;text-align:center}
.score-low{color:#f39c12}
.score-mid{color:#3498db}
.score-high{color:#2ecc71}
.detail{font-size:11px;line-height:1.4;color:#bbb;word-break:break-all;max-height:120px;overflow-y:auto}
</style>
</head>
<body>
<div class="zoom-overlay" id="zoom-overlay" onclick="closeZoom()"></div>
<img id="zoom-image" class="zoom-img" src="" alt="" style="display:none">
<h1>Scoring Report</h1>
<div class="toolbar">
<button class="btn-script" onclick="exportDeleteScript()">🗑 Generate Delete Script (<span id="del-count">0</span>)</button>
<button class="btn-retry" onclick="exportRetryList()">🔄 Export Rerun Prompts</button>
<button class="btn-fav-export" onclick="exportFavorites()">⭐ Export Favorites (<span id="fav-count">0</span>)</button>
<button class="btn-suggest" onclick="exportSuggested()">💡 Export Suggestions</button>
</div>
<div class="scroll-wrap">
<table>
<tr><th class="col-idx">#</th><th class="col-seed">Seed</th><th class="col-img">Image</th><th style="width:55px">Score</th><th class="col-act">Actions</th><th style="max-width:260px">Details</th></tr>
"""

        html += "\n".join(table_rows_html)

        html += """
</table>
</div>
<script>
var DELETED = new Set();
var RERUN = new Set();
var FAVORITES = new Set();
var ROW_DATA = [""" + ",".join(row_data_js) + """
];
function getHtmlDir() {
  var href = window.location.href;
  var path = decodeURIComponent(href.replace(/^file:\\/\\/\\/?/, ''));
  path = path.replace(/\\//g, '\\\\');
  var lastSlash = path.lastIndexOf('\\\\');
  return path.substring(0, lastSlash);
}
function openZoom(src) {
  document.getElementById('zoom-image').src = src;
  document.getElementById('zoom-image').style.display = 'block';
  document.getElementById('zoom-overlay').classList.add('active');
  document.body.style.overflow = 'hidden';
}
function closeZoom() {
  zoomScale = 1;
  panX = 0; panY = 0;
  document.getElementById('zoom-image').style.display = 'none';
  document.getElementById('zoom-image').style.transform = 'translate(-50%, -50%) scale(1)';
  document.getElementById('zoom-overlay').classList.remove('active');
  document.body.style.overflow = '';
}
var zoomScale = 1, panX = 0, panY = 0, dragging = false, dragStartX = 0, dragStartY = 0;
function updateZoomTransform() {
  var zi = document.getElementById('zoom-image');
  zi.style.transform = 'translate(calc(-50% + ' + panX + 'px), calc(-50% + ' + panY + 'px)) scale(' + zoomScale.toFixed(2) + ')';
}
document.getElementById('zoom-overlay').addEventListener('wheel', handleZoomWheel);
document.getElementById('zoom-image').addEventListener('wheel', handleZoomWheel);
function handleZoomWheel(e) {
  e.preventDefault();
  var zi = document.getElementById('zoom-image');
  if (zi.style.display !== 'block') return;
  var oldScale = zoomScale;
  zoomScale += e.deltaY > 0 ? -0.15 : 0.15;
  zoomScale = Math.max(0.5, Math.min(5, zoomScale));
  // Zoom centered on mouse position (like WPS image viewer)
  var ratio = zoomScale / oldScale;
  var mx = e.clientX, my = e.clientY;
  var cx = window.innerWidth / 2 + panX;
  var cy = window.innerHeight / 2 + panY;
  panX = mx - (mx - cx) * ratio - window.innerWidth / 2;
  panY = my - (my - cy) * ratio - window.innerHeight / 2;
  updateZoomTransform();
}
document.getElementById('zoom-image').addEventListener('mousedown', function(e) {
  e.preventDefault();
  dragging = true;
  dragStartX = e.clientX - panX;
  dragStartY = e.clientY - panY;
  this.style.cursor = 'grabbing';
});
document.addEventListener('mousemove', function(e) {
  if (!dragging) return;
  panX = e.clientX - dragStartX;
  panY = e.clientY - dragStartY;
  updateZoomTransform();
});
document.addEventListener('mouseup', function() {
  if (dragging) {
    dragging = false;
    document.getElementById('zoom-image').style.cursor = 'grab';
  }
});
document.getElementById('zoom-image').style.cursor = 'grab';
document.addEventListener('keydown', function(e) {
  if (e.key === 'Escape') {
    closeZoom();
  }
});
function toggleDelete(idx) {
  var btn = document.getElementById('del-btn-' + idx);
  var row = document.getElementById('row-' + idx);
  if (btn.disabled) return; // Already disabled, cannot toggle
  if (DELETED.has(idx)) {
    DELETED.delete(idx);
    row.classList.remove('deleted');
    btn.textContent = 'Delete';
  } else {
    DELETED.add(idx);
    row.classList.add('deleted');
    btn.textContent = 'Undo';
  }
  document.getElementById('del-count').textContent = DELETED.size;
}
function toggleRerun(idx) {
  var btn = document.getElementById('rr-btn-' + idx);
  if (RERUN.has(idx)) {
    RERUN.delete(idx);
    btn.textContent = 'Rerun';
    btn.classList.remove('btn-rerun-on');
  } else {
    RERUN.add(idx);
    btn.textContent = 'Marked';
    btn.classList.add('btn-rerun-on');
  }
}
function toggleFavorite(idx) {
  var btn = document.getElementById('fv-btn-' + idx);
  if (FAVORITES.has(idx)) {
    FAVORITES.delete(idx);
    btn.textContent = 'Favorite';
    btn.classList.remove('btn-fav-on');
  } else {
    FAVORITES.add(idx);
    btn.textContent = 'Faved';
    btn.classList.add('btn-fav-on');
  }
  document.getElementById('fav-count').textContent = FAVORITES.size;
}
function exportDeleteScript() {
  if (DELETED.size === 0) { alert('No images marked for deletion'); return; }
  var dir = getHtmlDir();
  if (!dir) { alert('Cannot get HTML directory path, please create delete script manually'); return; }
  var lines = ['@echo off', 'chcp 65001 >nul', '', 'echo Will delete ' + DELETED.size + ' files...', 'echo Path: ' + dir, ''];
  DELETED.forEach(function(idx) {
    lines.push('del /q "' + dir + '\\\\' + ROW_DATA[idx].filename + '"');
  });
  lines.push('');
  lines.push('echo Deletion complete!');
  lines.push('pause');
  downloadFile('delete.bat', lines.join('\\r\\n'));
  if (confirm('Delete script downloaded! Please run delete.bat, then click OK to disable undo.')) {
    DELETED.forEach(function(idx) {
      var btn = document.getElementById('del-btn-' + idx);
      if (btn) {
        btn.disabled = true;
        btn.style.opacity = '0.6';
        btn.style.cursor = 'not-allowed';
        btn.textContent = 'Deleted';
      }
    });
    alert('Undo disabled, you may refresh the page now.');
  }
}
function exportRetryList() {
  function getPromptText(idx) {
    var el = document.getElementById('prompt-text-' + idx);
    if (el) {
      var text = el.textContent.trim();
      if (text) return text;
    }
    return ROW_DATA[idx] ? ROW_DATA[idx].orig_prompt : '';
  }
  if (RERUN.size === 0) { alert('No images marked for rerun'); return; }
  var lines = [];
  RERUN.forEach(function(idx) {
    var pi = ROW_DATA[idx] ? ROW_DATA[idx].prompt_index : '';
    var text = getPromptText(idx);
    if (text) lines.push('<#' + pi + '#> ' + text);
  });
  downloadFile('retry_prompts.txt', lines.join('\\n'));
}
function exportFavorites() {
  if (FAVORITES.size === 0) { alert('No favorites to export'); return; }
  var lines = [];
  FAVORITES.forEach(function(idx) {
    var pi = ROW_DATA[idx] ? ROW_DATA[idx].prompt_index : '';
    var seed = ROW_DATA[idx] ? ROW_DATA[idx].seed : '';
    var text = '';
    var el = document.getElementById('prompt-text-' + idx);
    if (el) { text = el.textContent.trim(); }
    if (!text && ROW_DATA[idx]) { text = ROW_DATA[idx].orig_prompt; }
    if (text) lines.push('<#' + pi + '#> ' + text + ' @seed:' + seed);
  });
  downloadFile('favorite_prompts.txt', lines.join('\\n'));
}
function exportSuggested() {
  var lines = [];
  ROW_DATA.forEach(function(row) {
    if (row.suggested_prompt) {
      lines.push('<#' + row.prompt_index + '#> ' + row.suggested_prompt);
    }
  });
  if (lines.length === 0) { alert('No suggested prompts (check that scoring instruction requires "suggested_prompt" field)'); return; }
  downloadFile('suggested_prompts.txt', lines.join('\\n'));
}
function downloadFile(name, content) {
  var blob = new Blob([content], {type: 'text/plain;charset=utf-8'});
  var a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
</script>
</body></html>"""

        report_path = os.path.join(base_path, "report.html")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[ReportAndPack] Report generated: {report_path}")

    @staticmethod
    def _find_run_dir(base_path):
        """Find the latest run_ subfolder under base_path"""
        run_dirs = sorted(glob.glob(os.path.join(base_path, "run_*")), reverse=True)
        if run_dirs:
            print(f"[ReportAndPack] Using run directory: {run_dirs[0]}")
            return run_dirs[0]
        return None


# ============================================================
# ComfyUI Node Registration
# ============================================================
NODE_CLASS_MAPPINGS = {
    "PromptListLoader": PromptListLoader,
    "Qwen3VLScore": Qwen3VLScore,
    "ImageMetadataSaver": ImageMetadataSaver,
    "ReportAndPack": ReportAndPack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptListLoader": "Prompt List Loader",
    "Qwen3VLScore": "Qwen3-VL Scorer",
    "ImageMetadataSaver": "Image & Metadata Saver",
    "ReportAndPack": "HTML Report & Pack",
}
