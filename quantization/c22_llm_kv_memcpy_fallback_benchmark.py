import os
import re
import json
import time
import shutil
import subprocess
import traceback
from pathlib import Path
import types
import numpy as np
import onnx
import onnxruntime as ort
import torch
import uuid
from collections import defaultdict, Counter
# =========================
# 固定 benchmark 参数
# =========================
MEMCPY_BYTES_DIAG = os.environ.get("MEMCPY_BYTES_DIAG", "0") == "1"

MODEL_ID = os.environ.get("HF_MODEL_ID", "distilgpt2")

SEED = int(os.environ.get("SEED", "20260513"))
BATCH = int(os.environ.get("BATCH", "4"))
PROMPT_LEN = int(os.environ.get("PROMPT_LEN", "64"))
GENERATE_LEN = int(os.environ.get("GENERATE_LEN", "64"))
VOCAB_SIZE = int(os.environ.get("VOCAB_SIZE", "50257"))

WARMUP = int(os.environ.get("BENCH_WARMUP", "3"))
ITERS = int(os.environ.get("BENCH_ITERS", "10"))

OPSET = int(os.environ.get("OPSET", "17"))

ONNX_DIR = Path(os.environ.get("ONNX_KV_DIR", "./onnx_kv_distilgpt2"))
FP16_DIR = Path(os.environ.get("ONNX_KV_FP16_DIR", "./onnx_kv_distilgpt2_fp16"))
INT8_DIR = Path(os.environ.get("ONNX_KV_INT8_DIR", "./onnx_kv_distilgpt2_int8_qdq"))

RESULT_JSON = "c11_llm_kv_prefill_decode_results.json"
RESULT_CSV = "c11_llm_kv_prefill_decode_results.csv"

# 本轮实验不再考虑 FP16 ONNX 全图转换和 INT8 QDQ
MAKE_FP16 = os.environ.get("MAKE_FP16", "0") == "1"
MAKE_INT8 = os.environ.get("MAKE_INT8", "0") == "1"

# 新增评估维度开关
ENABLE_ONNX_CPU_BASELINE_CORRECTNESS = os.environ.get("ENABLE_ONNX_CPU_BASELINE_CORRECTNESS", "1") == "1"
ENABLE_ORT_PROFILING = os.environ.get("ENABLE_ORT_PROFILING", "1") == "1"



# TensorRT tuning
TRT_BUILDER_LEVEL = os.environ.get("TRT_BUILDER_LEVEL", "1")
TRT_WORKSPACE_MB = int(os.environ.get("TRT_WORKSPACE_MB", "512"))
TRT_WORKSPACE_BYTES = TRT_WORKSPACE_MB << 20

# correctness benchmark 会复用这里保存的 session
CORRECTNESS_SESSION_MAP = {}

# 如果你只想跑性能 benchmark，可以改成 False
KEEP_CORRECTNESS_SESSIONS = True

# =========================
# 工具函数
# =========================

def _fmt_bytes(n):
    n = float(n)
    units = ["B", "KB", "MB", "GB", "TB"]
    for u in units:
        if n < 1024.0:
            return f"{n:.3f} {u}"
        n /= 1024.0
    return f"{n:.3f} PB"


def _summarize_numpy_mapping_bytes(tag, mapping, max_items=40):
    rows = []
    total = 0

    for name, value in mapping.items():
        if isinstance(value, np.ndarray):
            nbytes = int(value.nbytes)
            total += nbytes
            rows.append((nbytes, name, value.shape, str(value.dtype)))
        else:
            rows.append((0, name, type(value), "-"))

    rows.sort(key=lambda x: x[0], reverse=True)

    print(f"\n[MEMCPY_BYTES_DIAG][{tag}] total numpy input bytes = {_fmt_bytes(total)}")
    for nbytes, name, shape, dtype in rows[:max_items]:
        print(
            f"[MEMCPY_BYTES_DIAG][{tag}] "
            f"name={name:70s} shape={str(shape):28s} dtype={dtype:12s} bytes={_fmt_bytes(nbytes)}"
        )

    return total


def _summarize_numpy_outputs_bytes(tag, output_names, outputs, max_items=40):
    rows = []
    total = 0

    for name, value in zip(output_names, outputs):
        if isinstance(value, np.ndarray):
            nbytes = int(value.nbytes)
            total += nbytes
            rows.append((nbytes, name, value.shape, str(value.dtype)))
        else:
            rows.append((0, name, type(value), "-"))

    rows.sort(key=lambda x: x[0], reverse=True)

    print(f"\n[MEMCPY_BYTES_DIAG][{tag}] total numpy output bytes = {_fmt_bytes(total)}")
    for nbytes, name, shape, dtype in rows[:max_items]:
        print(
            f"[MEMCPY_BYTES_DIAG][{tag}] "
            f"name={name:70s} shape={str(shape):28s} dtype={dtype:12s} bytes={_fmt_bytes(nbytes)}"
        )

    return total



def load_real_prompts_jsonl(path, limit=None):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj.setdefault("id", f"prompt_{i}")
            obj.setdefault("category", "unknown")
            items.append(obj)
            if limit is not None and len(items) >= limit:
                break
    return items


def get_logits_from_ort_outputs(sess, outputs):
    """
    从 ORT outputs 里找 logits。
    优先找 output name 包含 logits 的输出，否则默认第 0 个输出。
    """
    output_names = [o.name for o in sess.get_outputs()]
    for i, name in enumerate(output_names):
        if "logits" in name.lower():
            return outputs[i]
    return outputs[0]


def extract_last_token_logits(logits):
    """
    支持 logits shape:
      [batch, seq, vocab]
      [batch, vocab]
      [vocab]
    返回 batch 0 的最后一个 token logits: [vocab]
    """
    x = np.asarray(logits)

    if x.ndim == 3:
        return x[0, -1, :].astype(np.float32)
    elif x.ndim == 2:
        return x[0, :].astype(np.float32)
    elif x.ndim == 1:
        return x.astype(np.float32)
    else:
        raise ValueError(f"Unexpected logits shape: {x.shape}")


def cosine_similarity_1d(a, b, eps=1e-12):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < eps:
        return 1.0
    return float(np.dot(a, b) / denom)


def topk_indices(logits, k=5):
    x = np.asarray(logits).reshape(-1)
    if k >= x.shape[0]:
        return np.argsort(-x)
    idx = np.argpartition(-x, k)[:k]
    idx = idx[np.argsort(-x[idx])]
    return idx


def compare_one_step_logits(ref_logits, cand_logits, topk=5):
    ref = extract_last_token_logits(ref_logits)
    cand = extract_last_token_logits(cand_logits)

    ref_top1 = int(np.argmax(ref))
    cand_top1 = int(np.argmax(cand))

    ref_topk = topk_indices(ref, topk)
    cand_topk = topk_indices(cand, topk)

    diff = cand - ref

    return {
        "ref_top1": ref_top1,
        "cand_top1": cand_top1,
        "top1_match": bool(ref_top1 == cand_top1),
        "cand_top1_in_ref_topk": bool(cand_top1 in set(map(int, ref_topk))),
        "ref_top1_in_cand_topk": bool(ref_top1 in set(map(int, cand_topk))),
        "cosine": cosine_similarity_1d(ref, cand),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "ref_top1_logit": float(ref[ref_top1]),
        "cand_top1_logit": float(cand[cand_top1]),
        "ref_logit_at_cand_top1": float(ref[cand_top1]),
        "cand_logit_at_ref_top1": float(cand[ref_top1]),
        "ref_top1_margin": float(ref[ref_topk[0]] - ref[ref_topk[1]]) if len(ref_topk) > 1 else 0.0,
        "cand_top1_margin": float(cand[cand_topk[0]] - cand[cand_topk[1]]) if len(cand_topk) > 1 else 0.0,
    }


def compare_generation_traces(
    ref_trace,
    cand_trace,
    tokenizer=None,
    prompt_id=None,
    category=None,
    prompt=None,
    topk=5,
):
    ref_logits_list = ref_trace["trace_logits"]
    cand_logits_list = cand_trace["trace_logits"]

    n = min(len(ref_logits_list), len(cand_logits_list))

    step_rows = []
    first_mismatch_pos = -1

    for step in range(n):
        row = compare_one_step_logits(
            ref_logits_list[step],
            cand_logits_list[step],
            topk=topk,
        )
        row["step"] = step
        row["prompt_id"] = prompt_id
        row["category"] = category

        if tokenizer is not None:
            row["ref_top1_text"] = tokenizer.decode([row["ref_top1"]], skip_special_tokens=False)
            row["cand_top1_text"] = tokenizer.decode([row["cand_top1"]], skip_special_tokens=False)

        if not row["top1_match"] and first_mismatch_pos < 0:
            first_mismatch_pos = step

        step_rows.append(row)

    if n == 0:
        return {
            "prompt_id": prompt_id,
            "category": category,
            "prompt": prompt,
            "num_steps": 0,
            "top1_match_rate": 0.0,
            "top5_contains_rate": 0.0,
            "cosine_mean": 0.0,
            "cosine_min": 0.0,
            "max_abs_diff_max": 0.0,
            "mean_abs_diff_mean": 0.0,
            "rmse_mean": 0.0,
            "first_mismatch_pos": -1,
        }, []

    top1_match_rate = float(np.mean([x["top1_match"] for x in step_rows]))
    top5_contains_rate = float(np.mean([x["cand_top1_in_ref_topk"] for x in step_rows]))

    cosines = [x["cosine"] for x in step_rows]
    max_abs = [x["max_abs_diff"] for x in step_rows]
    mean_abs = [x["mean_abs_diff"] for x in step_rows]
    rmses = [x["rmse"] for x in step_rows]

    summary = {
        "prompt_id": prompt_id,
        "category": category,
        "prompt": prompt,
        "num_steps": n,
        "top1_match_rate": top1_match_rate,
        "top5_contains_rate": top5_contains_rate,
        "cosine_mean": float(np.mean(cosines)),
        "cosine_min": float(np.min(cosines)),
        "max_abs_diff_max": float(np.max(max_abs)),
        "mean_abs_diff_mean": float(np.mean(mean_abs)),
        "rmse_mean": float(np.mean(rmses)),
        "first_mismatch_pos": int(first_mismatch_pos),
    }

    if first_mismatch_pos >= 0:
        fm = step_rows[first_mismatch_pos]
        summary["first_mismatch_ref_token_id"] = fm["ref_top1"]
        summary["first_mismatch_cand_token_id"] = fm["cand_top1"]
        summary["first_mismatch_ref_token_text"] = fm.get("ref_top1_text")
        summary["first_mismatch_cand_token_text"] = fm.get("cand_top1_text")
        summary["first_mismatch_ref_margin"] = fm["ref_top1_margin"]
        summary["first_mismatch_cand_margin"] = fm["cand_top1_margin"]

    return summary, step_rows


def aggregate_correctness_summaries(prompt_summaries, step_rows):
    if not prompt_summaries:
        return {}

    mismatch_positions = [
        x["first_mismatch_pos"]
        for x in prompt_summaries
        if x["first_mismatch_pos"] >= 0
    ]

    by_category = defaultdict(list)
    for row in prompt_summaries:
        by_category[row.get("category", "unknown")].append(row)

    category_summary = {}
    for cat, rows in by_category.items():
        category_summary[cat] = {
            "num_prompts": len(rows),
            "top1_match_rate_mean": float(np.mean([x["top1_match_rate"] for x in rows])),
            "cosine_mean": float(np.mean([x["cosine_mean"] for x in rows])),
            "prompt_with_mismatch_rate": float(np.mean([x["first_mismatch_pos"] >= 0 for x in rows])),
        }

    mismatch_by_step = Counter()
    mismatch_by_ref_token = Counter()

    for row in step_rows:
        if not row["top1_match"]:
            mismatch_by_step[row["step"]] += 1
            mismatch_by_ref_token[row["ref_top1"]] += 1

    return {
        "num_prompts": len(prompt_summaries),
        "top1_match_rate_mean": float(np.mean([x["top1_match_rate"] for x in prompt_summaries])),
        "top1_match_rate_min": float(np.min([x["top1_match_rate"] for x in prompt_summaries])),
        "top5_contains_rate_mean": float(np.mean([x["top5_contains_rate"] for x in prompt_summaries])),
        "cosine_mean": float(np.mean([x["cosine_mean"] for x in prompt_summaries])),
        "cosine_min": float(np.min([x["cosine_min"] for x in prompt_summaries])),
        "prompt_with_mismatch_rate": float(np.mean([x["first_mismatch_pos"] >= 0 for x in prompt_summaries])),
        "first_mismatch_pos_mean": float(np.mean(mismatch_positions)) if mismatch_positions else -1.0,
        "first_mismatch_pos_p50": float(np.percentile(mismatch_positions, 50)) if mismatch_positions else -1.0,
        "first_mismatch_pos_p90": float(np.percentile(mismatch_positions, 90)) if mismatch_positions else -1.0,
        "mismatch_by_step_top20": mismatch_by_step.most_common(20),
        "mismatch_by_ref_token_top20": mismatch_by_ref_token.most_common(20),
        "category_summary": category_summary,
    }


def save_correctness_outputs(output_prefix, global_summary, prompt_summaries, step_rows):
    summary_path = f"{output_prefix}_summary.json"
    prompts_path = f"{output_prefix}_prompts.jsonl"
    steps_path = f"{output_prefix}_steps.jsonl"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(global_summary, f, ensure_ascii=False, indent=2)

    with open(prompts_path, "w", encoding="utf-8") as f:
        for row in prompt_summaries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(steps_path, "w", encoding="utf-8") as f:
        for row in step_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("[CORRECTNESS] saved:", summary_path)
    print("[CORRECTNESS] saved:", prompts_path)
    print("[CORRECTNESS] saved:", steps_path)


def run_cmd(cmd):
    print("[CMD]", " ".join(cmd))
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def make_prompt_inputs():
    rng = np.random.default_rng(SEED)
    input_ids = rng.integers(
        low=0,
        high=VOCAB_SIZE,
        size=(BATCH, PROMPT_LEN),
        dtype=np.int64,
    )
    attention_mask = np.ones((BATCH, PROMPT_LEN), dtype=np.int64)
    return input_ids, attention_mask


def is_past_name(name):
    n = name.lower()
    return ("past" in n) and (("key" in n) or ("value" in n) or ("kv" in n))


def is_present_name(name):
    n = name.lower()
    return ("present" in n) and (("key" in n) or ("value" in n) or ("kv" in n))


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def inspect_onnx(path):
    m = onnx.load(str(path))
    inputs = []
    outputs = []
    for x in m.graph.input:
        shape = []
        tensor_type = x.type.tensor_type
        if tensor_type.HasField("shape"):
            for d in tensor_type.shape.dim:
                if d.dim_value:
                    shape.append(d.dim_value)
                elif d.dim_param:
                    shape.append(d.dim_param)
                else:
                    shape.append("?")
        elem_type = tensor_type.elem_type
        inputs.append((x.name, shape, elem_type))
    for x in m.graph.output:
        shape = []
        tensor_type = x.type.tensor_type
        if tensor_type.HasField("shape"):
            for d in tensor_type.shape.dim:
                if d.dim_value:
                    shape.append(d.dim_value)
                elif d.dim_param:
                    shape.append(d.dim_param)
                else:
                    shape.append("?")
        elem_type = tensor_type.elem_type
        outputs.append((x.name, shape, elem_type))
    return inputs, outputs

def find_prefill_and_decode_models(folder):
    onnx_files = sorted(Path(folder).glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No ONNX files found in {folder}")

    candidates = []
    for f in onnx_files:
        inputs, outputs = inspect_onnx(f)
        input_names = [x[0] for x in inputs]
        output_names = [x[0] for x in outputs]
        has_past_input = any(is_past_name(n) for n in input_names)
        has_present_output = any(is_present_name(n) for n in output_names)
        candidates.append({
            "path": f,
            "has_past_input": has_past_input,
            "has_present_output": has_present_output,
            "inputs": input_names,
            "outputs": output_names,
        })

    print("=" * 100)
    print("ONNX model candidates in", folder)
    for c in candidates:
        print(" ", c["path"])
        print("    has_past_input:", c["has_past_input"], "has_present_output:", c["has_present_output"])
        print("    inputs:", c["inputs"][:12], "..." if len(c["inputs"]) > 12 else "")
        print("    outputs:", c["outputs"][:12], "..." if len(c["outputs"]) > 12 else "")

    prefill = None
    decode = None

    # 情况 1：传统两模型导出
    for c in candidates:
        if (not c["has_past_input"]) and c["has_present_output"]:
            prefill = c["path"]

    for c in candidates:
        if c["has_past_input"] and c["has_present_output"]:
            decode = c["path"]

    # 情况 2：Optimum 导出的单个 with-past 模型
    # 这个模型可以同时用于：
    #   prefill: past_seq_len = 0
    #   decode : past_seq_len > 0
    if prefill is None and decode is not None:
        print("[INFO] No separate no-past prefill model found.")
        print("[INFO] Use the same with-past ONNX model for both prefill and decode.")
        prefill = decode

    if prefill is None or decode is None:
        raise RuntimeError(
            f"Could not find usable KV-cache model in {folder}. "
            f"Need either two models: no-past prefill + with-past decode, "
            f"or one with-past model usable with empty past."
        )

    return prefill, decode

def patch_gpt2_decode_attention_no_causal_mask(model):
    """
    Patch GPT2 attention for decode-only ONNX export.

    For single-token autoregressive decode with valid KV cache, the causal mask is redundant:
      q_len = 1
      key_len = past_len + 1
      the current query can attend to all previous keys and itself.

    This avoids ONNX tracing a fixed-length internal causal mask, which otherwise causes
    Expand/broadcast errors when past_len grows from 65 to 66, 67, ...
    """

    try:
        from transformers.models.gpt2 import modeling_gpt2
    except Exception as e:
        print("[WARN] Cannot import transformers.models.gpt2.modeling_gpt2:", repr(e))
        modeling_gpt2 = None

    def eager_attention_forward_no_causal(
        module,
        query,
        key,
        value,
        attention_mask,
        head_mask=None,
        **kwargs,
    ):
        """
        Decode-only GPT2 attention for ONNX export.

        In this transformers version, attention_interface should return:
        attn_output:  [batch, query_len, num_heads, head_dim]
        attn_weights: [batch, num_heads, query_len, key_len]

        GPT2Attention.forward will then reshape attn_output to:
        [batch, query_len, hidden_size]

        For single-token autoregressive decode with valid KV cache, causal mask and
        padding attention_mask are redundant, so both are intentionally skipped.
        """

        # query/key/value are usually:
        #   [batch, num_heads, query_len, head_dim]
        #   [batch, num_heads, key_len,   head_dim]
        #   [batch, num_heads, key_len,   head_dim]
        attn_weights = torch.matmul(query, key.transpose(-1, -2))

        if getattr(module, "scale_attn_weights", False):
            attn_weights = attn_weights / (float(value.size(-1)) ** 0.5)

        if getattr(module, "scale_attn_by_inverse_layer_idx", False):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None:
                attn_weights = attn_weights / float(layer_idx + 1)

        # Critical:
        # Do not apply causal mask.
        # Do not add attention_mask.
        # In decode q_len=1 with no padding, both are redundant.
        # More importantly, the internal mask can be traced with a fixed key_len and
        # break dynamic KV length in ONNX.
        attention_mask = None

        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = attn_weights.type(value.dtype)

        dropout_p = kwargs.get("dropout", 0.0)
        if dropout_p and dropout_p > 0.0:
            attn_weights = torch.nn.functional.dropout(
                attn_weights,
                p=dropout_p,
                training=module.training,
            )

        if head_mask is not None:
            attn_weights = attn_weights * head_mask

        attn_output = torch.matmul(attn_weights, value)
        # [batch, num_heads, query_len, head_dim]

        # Important:
        # Do NOT flatten to [batch, query_len, hidden_size] here.
        # This transformers version flattens after attention_interface returns.
        attn_output = attn_output.transpose(1, 2).contiguous()
        # [batch, query_len, num_heads, head_dim]

        return attn_output, attn_weights



     

    def old_attn_no_causal(self, query, key, value, attention_mask=None, head_mask=None):
        attn_weights = torch.matmul(query, key.transpose(-1, -2))

        if getattr(self, "scale_attn_weights", False):
            attn_weights = attn_weights / (float(value.size(-1)) ** 0.5)

        if getattr(self, "scale_attn_by_inverse_layer_idx", False):
            layer_idx = getattr(self, "layer_idx", None)
            if layer_idx is not None:
                attn_weights = attn_weights / float(layer_idx + 1)

        # Intentionally skip GPT2 internal causal mask.

        # Ignore attention_mask for decode-only export.
        attention_mask = None

        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = attn_weights.type(value.dtype)

        if hasattr(self, "attn_dropout"):
            attn_weights = self.attn_dropout(attn_weights)

        if head_mask is not None:
            attn_weights = attn_weights * head_mask

        attn_output = torch.matmul(attn_weights, value)
        return attn_output, attn_weights

    # Newer transformers path: GPT2Attention.forward calls modeling_gpt2.eager_attention_forward.
    if modeling_gpt2 is not None and hasattr(modeling_gpt2, "eager_attention_forward"):
        modeling_gpt2.eager_attention_forward = eager_attention_forward_no_causal
        print("[PATCH] Patched modeling_gpt2.eager_attention_forward to skip causal mask for decode export.")

    # Older transformers path: GPT2Attention.forward calls self._attn.
    patched_count = 0
    try:
        for block in model.transformer.h:
            if hasattr(block, "attn") and hasattr(block.attn, "_attn"):
                block.attn._attn = types.MethodType(old_attn_no_causal, block.attn)
                patched_count += 1
    except Exception as e:
        print("[WARN] Failed to patch old GPT2Attention._attn:", repr(e))

    print(f"[PATCH] Patched old-style GPT2Attention._attn modules: {patched_count}")


def export_onnx_with_past():
    """
    Export DistilGPT2 ONNX models with KV cache using pure PyTorch exporter.

    This avoids optimum-cli / optimum exporter version mismatch.

    Generated files:
      onnx_kv_distilgpt2/prefill_model.onnx
      onnx_kv_distilgpt2/decode_model.onnx
    """
    if ONNX_DIR.exists() and list(ONNX_DIR.glob("*.onnx")):
        print(f"[SKIP] ONNX dir already exists: {ONNX_DIR}")
        return

    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("[EXPORT] Export ONNX with KV cache by torch.onnx.export")
    print("MODEL_ID:", MODEL_ID)
    print("OUTPUT:", ONNX_DIR)
    print("OPSET:", OPSET)

    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, GPT2Config

    torch.manual_seed(SEED)

    # Try local cache / online Hugging Face 
    try:
        print("[EXPORT] Loading pretrained model from local cache only:", MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            attn_implementation="eager",
            local_files_only=True,
        )
        print("[EXPORT] Loaded pretrained model from local cache.")
    except Exception as e:
        print("[WARN] Failed to load pretrained model from local cache:", repr(e))
        print("[WARN] Falling back to randomly initialized DistilGPT2-shaped GPT2LMHeadModel.")
        print("[WARN] This is OK for performance benchmarking; weights are random.")


        cfg = GPT2Config(
            vocab_size=50257,
            n_positions=1024,
            n_ctx=1024,
            n_embd=768,
            n_layer=6,
            n_head=12,
            use_cache=True,
            bos_token_id=50256,
            eos_token_id=50256,
        )

        # Important for torch.onnx legacy exporter:
        # avoid transformers 4.57 SDPA/vmap masking path.
        try:
            cfg._attn_implementation = "eager"
        except Exception:
            pass

        model = AutoModelForCausalLM.from_config(cfg)

    # Final safety override: force traditional attention implementation.
    try:
        model.config._attn_implementation = "eager"
    except Exception:
        pass

    model.eval()
    model.config.use_cache = True

    n_layer = int(model.config.n_layer)
    n_head = int(model.config.n_head)
    hidden_size = int(model.config.n_embd)
    head_dim = hidden_size // n_head

    print("[EXPORT] n_layer:", n_layer)
    print("[EXPORT] n_head:", n_head)
    print("[EXPORT] hidden_size:", hidden_size)
    print("[EXPORT] head_dim:", head_dim)


    class PrefillWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, position_ids):
            out = self.m(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )

            logits = out.logits

            # 保留 position_ids 为真实输入，避免被 ONNX 优化掉
            seq_len = input_ids.shape[1]
            pos_zero = position_ids[:, :seq_len].to(dtype=logits.dtype).unsqueeze(-1) * 0.0
            logits = logits + pos_zero

            flat = [logits]
            for layer_past in out.past_key_values:
                flat.append(layer_past[0])
                flat.append(layer_past[1])
            return tuple(flat)


    class DecodeWrapper(nn.Module):
        def __init__(self, m, n_layer):
            super().__init__()
            self.m = m
            self.n_layer = n_layer

        def forward(self, input_ids, position_ids, *past_flat):
            past_key_values = []
            for i in range(self.n_layer):
                k = past_flat[2 * i]
                v = past_flat[2 * i + 1]
                past_key_values.append((k, v))
            past_key_values = tuple(past_key_values)

            out = self.m(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )

            logits = out.logits

            # 保留 position_ids 为真实输入
            seq_len = input_ids.shape[1]
            pos_zero = position_ids[:, :seq_len].to(dtype=logits.dtype).unsqueeze(-1) * 0.0
            logits = logits + pos_zero

            flat = [logits]
            for layer_past in out.past_key_values:
                flat.append(layer_past[0])
                flat.append(layer_past[1])
            return tuple(flat)


    prefill_model = PrefillWrapper(model).eval()
    decode_model = DecodeWrapper(model, n_layer).eval()

    prefill_path = ONNX_DIR / "prefill_model.onnx"
    decode_path = ONNX_DIR / "decode_model.onnx"

    dummy_input_ids = torch.zeros((BATCH, PROMPT_LEN), dtype=torch.long)
    dummy_position_ids = torch.arange(PROMPT_LEN, dtype=torch.long).reshape(1, PROMPT_LEN).repeat(BATCH, 1)


    output_names = ["logits"]
    for i in range(n_layer):
        output_names.append(f"present.{i}.key")
        output_names.append(f"present.{i}.value")

    prefill_dynamic_axes = {
        "input_ids": {0: "batch", 1: "sequence"},
        "position_ids": {0: "batch", 1: "sequence"},
        "logits": {0: "batch", 1: "sequence"},
    }

    for i in range(n_layer):
        prefill_dynamic_axes[f"present.{i}.key"] = {0: "batch", 2: "past_sequence"}
        prefill_dynamic_axes[f"present.{i}.value"] = {0: "batch", 2: "past_sequence"}

    print("[EXPORT] Exporting prefill:", prefill_path)
    with torch.no_grad():
        torch.onnx.export(
            prefill_model,
            args=(dummy_input_ids,  dummy_position_ids),
            f=str(prefill_path),
            input_names=["input_ids",  "position_ids"],
            output_names=output_names,
            dynamic_axes=prefill_dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )

    patch_gpt2_decode_attention_no_causal_mask(model)

    decode_input_ids = torch.zeros((BATCH, 1), dtype=torch.long)
    decode_position_ids = torch.full((BATCH, 1), PROMPT_LEN, dtype=torch.long)



    past_inputs = []
    past_input_names = []
    for i in range(n_layer):
        k = torch.zeros((BATCH, n_head, PROMPT_LEN, head_dim), dtype=torch.float32)
        v = torch.zeros((BATCH, n_head, PROMPT_LEN, head_dim), dtype=torch.float32)
        past_inputs.extend([k, v])
        past_input_names.append(f"past.{i}.key")
        past_input_names.append(f"past.{i}.value")

 
    decode_input_names = ["input_ids",  "position_ids"] + past_input_names


    decode_dynamic_axes = {
        "input_ids": {0: "batch", 1: "decode_sequence"},
        "position_ids": {0: "batch", 1: "decode_sequence"},
        "logits": {0: "batch", 1: "decode_sequence"},
    }


    for i in range(n_layer):
        decode_dynamic_axes[f"past.{i}.key"] = {0: "batch", 2: "past_sequence"}
        decode_dynamic_axes[f"past.{i}.value"] = {0: "batch", 2: "past_sequence"}
        decode_dynamic_axes[f"present.{i}.key"] = {0: "batch", 2: "total_sequence"}
        decode_dynamic_axes[f"present.{i}.value"] = {0: "batch", 2: "total_sequence"}

    print("[EXPORT] Exporting decode:", decode_path)
    with torch.no_grad():
        torch.onnx.export(
            decode_model,
            args=(decode_input_ids, decode_position_ids, *past_inputs),
            f=str(decode_path),
            input_names=decode_input_names,
            output_names=output_names,
            dynamic_axes=decode_dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )

    print("[EXPORT] ONNX export completed.")
    print(" ", prefill_path)
    print(" ", decode_path)


def convert_models_to_fp16(prefill_fp32, decode_fp32):
    if not MAKE_FP16:
        return None, None

    FP16_DIR.mkdir(parents=True, exist_ok=True)
    prefill_fp16 = FP16_DIR / prefill_fp32.name
    decode_fp16 = FP16_DIR / decode_fp32.name

    if prefill_fp16.exists() and decode_fp16.exists():
        print("[SKIP] FP16 models already exist.")
        return prefill_fp16, decode_fp16

    try:
        from onnxconverter_common import float16
    except Exception as e:
        print("[WARN] Cannot import onnxconverter_common.float16:", repr(e))
        return None, None

    for src, dst in [(prefill_fp32, prefill_fp16), (decode_fp32, decode_fp16)]:
        print(f"[FP16] converting {src} -> {dst}")
        m = onnx.load(str(src))
        # keep_io_types=True: input_ids/attention_mask 保持 int64，past/logits IO 尽量保持兼容
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m16, str(dst))

    return prefill_fp16, decode_fp16

    
def collect_tensor_dtypes(model):
    """
    Collect known tensor element dtypes from graph inputs, outputs, value_info and initializers.
    Return:
      dict: tensor_name -> TensorProto elem_type
    """
    import onnx
    from onnx import TensorProto

    dtype_map = {}

    def add_value_info_dtype(vi):
        try:
            t = vi.type.tensor_type
            if t.elem_type != TensorProto.UNDEFINED:
                dtype_map[vi.name] = t.elem_type
        except Exception:
            pass

    for vi in model.graph.input:
        add_value_info_dtype(vi)

    for vi in model.graph.output:
        add_value_info_dtype(vi)

    for vi in model.graph.value_info:
        add_value_info_dtype(vi)

    for init in model.graph.initializer:
        dtype_map[init.name] = init.data_type

    return dtype_map


def add_value_info_for_tensor(graph, name, elem_type):
    """
    Add minimal value_info for newly created Cast output.
    Shape is intentionally left unknown.
    """
    import onnx

    vi = onnx.helper.make_tensor_value_info(
        name,
        elem_type,
        None,
    )
    graph.value_info.append(vi)
  


# ============================================================
# Mixed FP16 ONNX same-dtype legalizer
# Drop-in replacement
# ============================================================
def get_node_attribute(node, attr_name, default=None):
    for attr in node.attribute:
        if attr.name == attr_name:
            return attr
    return default


def get_cast_to_type(node):
    """
    Return target dtype of Cast node.
    """
    attr = get_node_attribute(node, "to", None)
    if attr is None:
        return None
    return attr.i


def propagate_tensor_dtypes(model, dtype_map, max_iter=8):
    """
    Propagate known tensor dtypes through common dtype-preserving ops.

    This is needed because shape_inference may fail before legalize, or may not
    annotate every intermediate tensor. Without this, Concat/MatMul/Gemm may be
    skipped because some input dtype is unknown.
    """
    from onnx import TensorProto

    # Output dtype == first input dtype
    first_input_dtype_ops = {
        "Identity",
        "Reshape",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "Flatten",
        "Slice",
        "Gather",
        "GatherElements",
        "GatherND",
        "Expand",
        "Tile",
        "Pad",
        "Dropout",
        "Where",  # output follows X/Y; if input 1 known, use it below specially
    }

    # Output dtype follows floating/data input if known.
    same_output_as_first_float_input_ops = {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Mod",
        "Min",
        "Max",
        "Mean",
        "Sum",
        "Gemm",
        "MatMul",
        "Concat",
        "LayerNormalization",
        "SkipLayerNormalization",
        "SimplifiedLayerNormalization",
        "RMSNormalization",
        "PRelu",
        "Clip",
    }

    comparison_ops = {
        "Equal",
        "Less",
        "LessOrEqual",
        "Greater",
        "GreaterOrEqual",
    }

    changed_total = 0

    for _ in range(max_iter):
        changed = 0

        for node in model.graph.node:
            # Cast has explicit output dtype.
            if node.op_type == "Cast":
                to_type = get_cast_to_type(node)
                if to_type is not None:
                    for out in node.output:
                        if out and dtype_map.get(out) != to_type:
                            dtype_map[out] = to_type
                            changed += 1
                continue

            # Comparison outputs are bool.
            if node.op_type in comparison_ops:
                for out in node.output:
                    if out and dtype_map.get(out) != TensorProto.BOOL:
                        dtype_map[out] = TensorProto.BOOL
                        changed += 1
                continue

            # Where(condition, X, Y): output follows X/Y, prefer X.
            if node.op_type == "Where":
                src_type = None
                if len(node.input) > 1 and node.input[1]:
                    src_type = dtype_map.get(node.input[1])
                if src_type is None and len(node.input) > 2 and node.input[2]:
                    src_type = dtype_map.get(node.input[2])

                if src_type is not None:
                    for out in node.output:
                        if out and dtype_map.get(out) != src_type:
                            dtype_map[out] = src_type
                            changed += 1
                continue

            # Simple dtype-preserving ops: output follows first input.
            if node.op_type in first_input_dtype_ops:
                if len(node.input) > 0 and node.input[0]:
                    src_type = dtype_map.get(node.input[0])
                    if src_type is not None:
                        for out in node.output:
                            if out and dtype_map.get(out) != src_type:
                                dtype_map[out] = src_type
                                changed += 1
                continue

            # Common data ops: output follows first known floating input.
            if node.op_type in same_output_as_first_float_input_ops:
                src_type = None
                for inp in node.input:
                    if not inp:
                        continue
                    t = dtype_map.get(inp)
                    if t in (TensorProto.FLOAT, TensorProto.FLOAT16):
                        src_type = t
                        break

                if src_type is not None:
                    for out in node.output:
                        if out and dtype_map.get(out) != src_type:
                            dtype_map[out] = src_type
                            changed += 1
                continue

        changed_total += changed

        if changed == 0:
            break

    print(f"[MIXED_FP16][LEGALIZE] Dtype propagation updated tensors: {changed_total}")
    return dtype_map


def get_value_info_elem_type(value_info):
    """
    Return ONNX TensorProto elem_type from ValueInfoProto.
    """
    t = value_info.type
    if not t.HasField("tensor_type"):
        return None

    tt = t.tensor_type
    if not tt.HasField("elem_type"):
        return None

    return tt.elem_type


def collect_tensor_dtypes(model):
    """
    Collect tensor elem_type from graph inputs/outputs/value_info/initializers.
    """
    dtype_map = {}

    for vi in model.graph.input:
        et = get_value_info_elem_type(vi)
        if et is not None:
            dtype_map[vi.name] = et

    for vi in model.graph.output:
        et = get_value_info_elem_type(vi)
        if et is not None:
            dtype_map[vi.name] = et

    for vi in model.graph.value_info:
        et = get_value_info_elem_type(vi)
        if et is not None:
            dtype_map[vi.name] = et

    for init in model.graph.initializer:
        dtype_map[init.name] = init.data_type

    return dtype_map

def debug_find_tensor_type_annotations(model, tensor_name):
    print("[DEBUG] Find tensor:", tensor_name)

    found = False

    for vi in model.graph.input:
        if vi.name == tensor_name:
            found = True
            print("[DEBUG] in graph.input:", vi)

    for vi in model.graph.output:
        if vi.name == tensor_name:
            found = True
            print("[DEBUG] in graph.output:", vi)

    for vi in model.graph.value_info:
        if vi.name == tensor_name:
            found = True
            print("[DEBUG] in graph.value_info:", vi)

    for init in model.graph.initializer:
        if init.name == tensor_name:
            found = True
            print("[DEBUG] in initializer:", init.name, init.data_type)

    for node in model.graph.node:
        if tensor_name in node.output:
            found = True
            print("[DEBUG] produced by node:", node.name, node.op_type)
            print(node)

        if tensor_name in node.input:
            found = True
            print("[DEBUG] consumed by node:", node.name, node.op_type)

    if not found:
        print("[DEBUG] tensor not found in annotations/nodes")


def clear_intermediate_value_info(model):
    n = len(model.graph.value_info)
    del model.graph.value_info[:]
    print(f"[MIXED_FP16] Cleared intermediate value_info: {n} -> 0")
    return model



# Ops whose selected inputs should have same dtype.
#
# If ORT later reports:
#   Type parameter (T) of Optype (SomeOp) bound to different types ...
#
# and this op's all data inputs require same dtype, just add:
#   SAME_DTYPE_OPS.add("SomeOp")
#
SAME_DTYPE_OPS = {
    # Elementwise arithmetic
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Min",
    "Max",
    "Mean",
    "Sum",

    # Linear algebra
    "Gemm",
    "MatMul",

    # Tensor combine
    "Concat",

    # Comparisons: inputs same type, output bool
    "Equal",
    "Less",
    "LessOrEqual",
    "Greater",
    "GreaterOrEqual",

    # Selection: condition is bool, X/Y same type
    "Where",

    # Common optional-range op
    "Clip",

    # Sometimes appears in NN graphs
    "PRelu",

    # Normalization ops
    # These also require their floating inputs to have the same dtype.
    "LayerNormalization",
    "SkipLayerNormalization",
    "SimplifiedLayerNormalization",
    "RMSNormalization",
}



# Special input groups.
#
# Default rule for an op in SAME_DTYPE_OPS:
#   all non-empty inputs are treated as one same-dtype group.
#
# For ops like Where(condition, X, Y), condition should NOT be cast.
# Only X/Y should be aligned.
#
SAME_DTYPE_INPUT_GROUPS = {
    # Where(condition, X, Y): only X and Y must have same dtype.
    "Where": [[1, 2]],

    # Clip(X, min, max): data/min/max generally should match if floating.
    # Optional min/max may be empty.
    "Clip": [[0, 1, 2]],

    # ONNX LayerNormalization(X, Scale, B)
    # X / Scale / B share type constraint T.
    # B may be optional depending on opset/exporter.
    "LayerNormalization": [[0, 1, 2]],

    # Common variants.
    # If some inputs are optional or missing, legalizer will skip missing indices.
    "RMSNormalization": [[0, 1, 2]],
    "SimplifiedLayerNormalization": [[0, 1, 2]],

    # ORT contrib SkipLayerNormalization often has:
    # input, skip, gamma, beta, bias...
    # The legalizer only touches FP16/FP32 inputs and skips int/bool/unknown.
    "SkipLayerNormalization": [[0, 1, 2, 3, 4, 5]],
}


def choose_target_dtype(
    op_type,
    input_types,
    output_types=None,
    force_fp32_ops=None,
    tie_prefer_fp16=True,
):
    """
    Choose target dtype for mixed FP16/FP32 inputs.

    Policy:
      1. If graph output explicitly requires FP16/FP32, respect it.
      2. If op_type is in force_fp32_ops, choose FP32.
      3. Otherwise choose majority dtype.
      4. If tie, prefer FP16 by default.

    This avoids always casting back to FP32.
    """
    from collections import Counter
    from onnx import TensorProto

    if force_fp32_ops is None:
        force_fp32_ops = set()

    float_types = {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
    }

    # Respect direct graph output dtype if known and unique.
    if output_types:
        known_output_float_types = [t for t in output_types if t in float_types]
        unique_output_types = set(known_output_float_types)
        if len(unique_output_types) == 1:
            return known_output_float_types[0]

    # Force selected ops to FP32 if requested.
    if op_type in force_fp32_ops:
        return TensorProto.FLOAT

    c = Counter([t for t in input_types if t in float_types])

    fp32_count = c.get(TensorProto.FLOAT, 0)
    fp16_count = c.get(TensorProto.FLOAT16, 0)

    if fp16_count > fp32_count:
        return TensorProto.FLOAT16

    if fp32_count > fp16_count:
        return TensorProto.FLOAT

    # Tie case.
    if tie_prefer_fp16:
        return TensorProto.FLOAT16

    return TensorProto.FLOAT

def sanitize_onnx_name_fragment(name):
    """
    Make a readable but safer name fragment.
    ONNX tensor names can contain '/', but for generated names it is safer
    to normalize them.
    """
    if name is None:
        return "noname"

    s = str(name)
    for ch in ["/", "\\", ":", " ", "\t", "\n", "\r", "(", ")", "[", "]"]:
        s = s.replace(ch, "_")
    return s


def collect_all_tensor_names(model):
    """
    Collect all tensor names already used in graph, including node inputs/outputs,
    graph inputs/outputs, value_info and initializers.
    """
    names = set()

    for vi in model.graph.input:
        if vi.name:
            names.add(vi.name)

    for vi in model.graph.output:
        if vi.name:
            names.add(vi.name)

    for vi in model.graph.value_info:
        if vi.name:
            names.add(vi.name)

    for init in model.graph.initializer:
        if init.name:
            names.add(init.name)

    for node in model.graph.node:
        for x in node.input:
            if x:
                names.add(x)
        for x in node.output:
            if x:
                names.add(x)

    return names


def collect_all_node_names(model):
    names = set()
    for node in model.graph.node:
        if node.name:
            names.add(node.name)
    return names


def make_unique_name(base, used_names):
    """
    Return a unique name not in used_names, and add it to used_names.
    """
    base = sanitize_onnx_name_fragment(base)

    if base not in used_names:
        used_names.add(base)
        return base

    i = 1
    while True:
        candidate = f"{base}__uniq_{i}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        i += 1



def legalize_mixed_float_same_dtype_ops(
    model,
    same_dtype_ops=None,
    same_dtype_input_groups=None,
    force_fp32_ops=None,
    tie_prefer_fp16=True,
    verbose=True,
):
    """
    Automatically fix illegal mixed FP16/FP32 inputs for ONNX ops that require
    same dtype.

    Examples:

      Add(FP16, FP32)
        -> Cast one input to selected target dtype
        -> Add(target, target)

      Concat(FP16, FP16, FP16, FP16, FP32)
        -> Cast the FP32 input to FP16 if FP16 is majority
        -> Concat(FP16, FP16, FP16, FP16, FP16)

      Gemm(FP16, FP16, FP32 bias)
        -> Cast bias FP32 to FP16
        -> Gemm(FP16, FP16, FP16)

      Where(condition_bool, FP16, FP32)
        -> only align X/Y, never cast condition

    This function only handles FP16/FP32 mixing.
    It will not cast int/bool/string tensors.
    """
    import onnx
    from onnx import TensorProto

    if same_dtype_ops is None:
        same_dtype_ops = SAME_DTYPE_OPS

    if same_dtype_input_groups is None:
        same_dtype_input_groups = SAME_DTYPE_INPUT_GROUPS

    if force_fp32_ops is None:
        force_fp32_ops = set()

    float_types = {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
    }

    comparison_ops = {
        "Equal",
        "Less",
        "LessOrEqual",
        "Greater",
        "GreaterOrEqual",
    }

    # Try to get as many intermediate dtypes as possible.
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as e:
        print("[WARN] ONNX shape inference before same-dtype legalize failed:", repr(e))

    dtype_map = collect_tensor_dtypes(model)
    dtype_map = propagate_tensor_dtypes(model, dtype_map)

    graph_output_types = {}
    for out in model.graph.output:
        et = get_value_info_elem_type(out)
        if et is not None:
            graph_output_types[out.name] = et

    new_nodes = []
    cast_id = 0
    fixed_count = 0

    legalize_uid = uuid.uuid4().hex[:8]

    used_tensor_names = collect_all_tensor_names(model)
    used_node_names = collect_all_node_names(model)

    for node in model.graph.node:
        if node.op_type not in same_dtype_ops:
            new_nodes.append(node)
            continue

        # Determine input groups.
        # Default: all inputs are one same-dtype group.
        if node.op_type in same_dtype_input_groups:
            groups = same_dtype_input_groups[node.op_type]
        else:
            groups = [list(range(len(node.input)))]

        node_was_fixed = False
        new_inputs = list(node.input)

        for group in groups:
            valid_indices = []
            valid_input_types = []

            for idx in group:
                if idx < 0 or idx >= len(node.input):
                    continue

                input_name = node.input[idx]

                # Optional input may be empty string.
                if not input_name:
                    continue

                input_type = dtype_map.get(input_name)

                # If dtype unknown, skip this input.
                if input_type is None:
                    continue

                valid_indices.append(idx)
                valid_input_types.append(input_type)

            # Only process FP16/FP32 mixed cases.
            float_input_types = [t for t in valid_input_types if t in float_types]

            has_fp32 = TensorProto.FLOAT in float_input_types
            has_fp16 = TensorProto.FLOAT16 in float_input_types

            if not (has_fp32 and has_fp16):
                continue

            # If this node directly produces graph output, respect graph output dtype.
            output_types = []
            for out_name in node.output:
                if out_name in graph_output_types:
                    output_types.append(graph_output_types[out_name])

            target_type = choose_target_dtype(
                op_type=node.op_type,
                input_types=float_input_types,
                output_types=output_types,
                force_fp32_ops=force_fp32_ops,
                tie_prefer_fp16=tie_prefer_fp16,
            )

            if target_type == TensorProto.FLOAT:
                suffix = "fp32"
            elif target_type == TensorProto.FLOAT16:
                suffix = "fp16"
            else:
                suffix = str(target_type)

            safe_node_name = node.name.replace("/", "_") if node.name else node.op_type

            # Insert Cast nodes immediately before current node.
            for idx in valid_indices:
                old_input = node.input[idx]
                old_type = dtype_map.get(old_input)

                if old_type not in float_types:
                    continue

                if old_type == target_type:
                    continue

                if target_type == TensorProto.FLOAT:
                    suffix = "fp32"
                elif target_type == TensorProto.FLOAT16:
                    suffix = "fp16"
                else:
                    suffix = str(target_type)

                # IMPORTANT:
                # Do NOT use old_input or node.name in generated tensor names.
                # old_input may be something like InsertedPrecisionFreeCast_*,
                # and using it in the new output name can conflict with ORT/type info.
                cast_output_base = (
                    f"__mixedfp16_legalizer_{legalize_uid}_cast_out_{cast_id}_{suffix}"
                )
                cast_output = make_unique_name(cast_output_base, used_tensor_names)

                cast_node_name_base = (
                    f"__mixedfp16_legalizer_{legalize_uid}_Cast_{cast_id}_{suffix}"
                )
                cast_node_name = make_unique_name(cast_node_name_base, used_node_names)

                cast_node = onnx.helper.make_node(
                    "Cast",
                    inputs=[old_input],
                    outputs=[cast_output],
                    name=cast_node_name,
                    to=target_type,
                )

                cast_id += 1

                new_nodes.append(cast_node)

                new_inputs[idx] = cast_output
                dtype_map[cast_output] = target_type


            if verbose:
                print(
                    "[MIXED_FP16][LEGALIZE] Fix",
                    node.op_type,
                    node.name,
                    "group",
                    group,
                    "from",
                    valid_input_types,
                    "to",
                    target_type,
                )

            node_was_fixed = True
            fixed_count += 1

        if node_was_fixed:
            node.input[:] = new_inputs

            # Update dtype map for outputs.
            #
            # Arithmetic / Gemm / MatMul / Concat / Where outputs follow data dtype.
            # Comparison outputs are bool.
            if node.op_type in comparison_ops:
                for out_name in node.output:
                    dtype_map[out_name] = TensorProto.BOOL
            else:
                inferred_out_type = None
                for inp in node.input:
                    t = dtype_map.get(inp)
                    if t in float_types:
                        inferred_out_type = t
                        break

                if inferred_out_type is not None:
                    for out_name in node.output:
                        dtype_map[out_name] = inferred_out_type

        new_nodes.append(node)

    if fixed_count > 0:
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)

    print(f"[MIXED_FP16][LEGALIZE] Fixed mixed same-dtype ops: {fixed_count}")

    return model


def validate_onnx_with_ort_cpu(model_path):
    """
    Optional but strongly recommended.
    Check whether ONNXRuntime can load this model before sending it to TensorRT.
    """
    try:
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        _ = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        print("[MIXED_FP16] ORT CPU load test passed.")

    except Exception as e:
        print("[ERROR] Mixed ONNX ORT CPU load test failed:", repr(e))
        raise
 

def check_duplicate_node_outputs(model):
    seen = {}
    duplicates = []

    for node in model.graph.node:
        for out in node.output:
            if not out:
                continue
            if out in seen:
                duplicates.append((out, seen[out], node.name))
            else:
                seen[out] = node.name

    if duplicates:
        print("[ERROR] Duplicate node output names found:")
        for name, first_node, second_node in duplicates[:20]:
            print("  ", name, "first:", first_node, "second:", second_node)
        raise RuntimeError(f"Duplicate node output names found: {len(duplicates)}")

    print("[MIXED_FP16] No duplicate node output names.")

def get_node_attribute_i(node, attr_name, default=None):
    for attr in node.attribute:
        if attr.name == attr_name:
            return attr.i
    return default


def force_fix_cast_output_type_annotations(model, verbose=True):
    """
    Remove stale value_info for internal tensors and fix graph output type
    if a graph output is produced by Cast.

    ORT error example:
      Cast(to=FLOAT16) output tensor has stale value_info tensor(float)

    This function removes conflicting internal value_info and fixes graph.output
    when necessary.
    """
    from onnx import TensorProto

    # Map Cast output name -> target dtype.
    cast_output_type = {}

    for node in model.graph.node:
        if node.op_type != "Cast":
            continue

        to_type = get_node_attribute_i(node, "to", None)
        if to_type is None:
            continue

        for out in node.output:
            if out:
                cast_output_type[out] = to_type

    if verbose:
        print(f"[MIXED_FP16][FIX] Cast outputs tracked: {len(cast_output_type)}")

    # 1) Remove ALL intermediate value_info.
    # This is the safest for ORT loading after manual graph edits.
    old_vi_count = len(model.graph.value_info)
    del model.graph.value_info[:]

    if verbose:
        print(f"[MIXED_FP16][FIX] Cleared value_info: {old_vi_count} -> 0")

    # 2) If a graph output is produced by Cast, graph.output must match Cast target type.
    fixed_outputs = 0

    for out_vi in model.graph.output:
        name = out_vi.name
        if name not in cast_output_type:
            continue

        target_type = cast_output_type[name]

        tt = out_vi.type.tensor_type
        if tt.elem_type != target_type:
            if verbose:
                print(
                    "[MIXED_FP16][FIX] Fix graph.output dtype:",
                    name,
                    tt.elem_type,
                    "->",
                    target_type,
                )
            tt.elem_type = target_type
            fixed_outputs += 1

    # 3) If an internal Cast output accidentally appears in graph.input, remove it.
    # Keep real external inputs only.
    node_outputs = set()
    for node in model.graph.node:
        for o in node.output:
            if o:
                node_outputs.add(o)

    old_inputs = list(model.graph.input)
    del model.graph.input[:]

    removed_bad_inputs = 0
    for inp in old_inputs:
        if inp.name in node_outputs:
            if verbose:
                print("[MIXED_FP16][FIX] Remove illegal graph.input for internal tensor:", inp.name)
            removed_bad_inputs += 1
            continue
        model.graph.input.append(inp)

    if verbose:
        print(
            f"[MIXED_FP16][FIX] fixed_outputs={fixed_outputs}, "
            f"removed_bad_inputs={removed_bad_inputs}"
        )

    return model

def final_rename_legalizer_cast_outputs(model, verbose=True):
    """
    Final hard cleanup:
    Rename outputs of Cast nodes inserted by mixed-fp16 legalizer to fresh names,
    and update all consumers.

    This avoids ORT seeing names like:
      InsertedPrecisionFreeCast___mixedfp16_legalizer_xxx_cast_out_11_fp16

    which may carry stale fp32 assumptions from float16 converter.
    """

    from onnx import TensorProto

    def get_cast_to_type(node):
        for attr in node.attribute:
            if attr.name == "to":
                return attr.i
        return None

    used_names = collect_all_tensor_names(model)

    rename_map = {}
    renamed = 0

    # First pass: decide renames.
    for node_idx, node in enumerate(model.graph.node):
        if node.op_type != "Cast":
            continue

        # Only touch our legalizer Cast nodes.
        if not node.name.startswith("__mixedfp16_legalizer_"):
            continue

        to_type = get_cast_to_type(node)

        if to_type == TensorProto.FLOAT16:
            suffix = "fp16"
        elif to_type == TensorProto.FLOAT:
            suffix = "fp32"
        else:
            suffix = str(to_type)

        for out_idx, old_out in enumerate(node.output):
            if not old_out:
                continue

            new_base = f"__final_mixedfp16_cast_out_{node_idx}_{out_idx}_{suffix}"
            new_out = make_unique_name(new_base, used_names)

            if verbose:
                print("[MIXED_FP16][FINAL_RENAME]", old_out, "->", new_out)

            rename_map[old_out] = new_out
            node.output[out_idx] = new_out
            renamed += 1

    if not rename_map:
        if verbose:
            print("[MIXED_FP16][FINAL_RENAME] No legalizer Cast outputs renamed.")
        return model

    # Second pass: update all node inputs.
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp in rename_map:
                node.input[i] = rename_map[inp]

    # Update graph outputs if needed.
    for out_vi in model.graph.output:
        if out_vi.name in rename_map:
            if verbose:
                print(
                    "[MIXED_FP16][FINAL_RENAME] graph.output",
                    out_vi.name,
                    "->",
                    rename_map[out_vi.name],
                )
            out_vi.name = rename_map[out_vi.name]

    # Update value_info if any remains.
    for vi in model.graph.value_info:
        if vi.name in rename_map:
            vi.name = rename_map[vi.name]

    # Update graph input names only if somehow an internal tensor is listed.
    # Normally this should not happen.
    for inp_vi in model.graph.input:
        if inp_vi.name in rename_map:
            if verbose:
                print(
                    "[MIXED_FP16][FINAL_RENAME][WARN] graph.input",
                    inp_vi.name,
                    "->",
                    rename_map[inp_vi.name],
                )
            inp_vi.name = rename_map[inp_vi.name]

    if verbose:
        print(f"[MIXED_FP16][FINAL_RENAME] Renamed legalizer Cast outputs: {renamed}")

    return model


def debug_print_legalizer_cast_nodes(model):
    from onnx import TensorProto

    print("[DEBUG] Legalizer Cast nodes:")

    count = 0

    for node in model.graph.node:
        if node.op_type != "Cast":
            continue

        if "__mixedfp16_legalizer_" not in node.name:
            continue

        to_type = None
        for attr in node.attribute:
            if attr.name == "to":
                to_type = attr.i
                break

        print(
            "[DEBUG]",
            "name=", node.name,
            "to=", to_type,
            "inputs=", list(node.input),
            "outputs=", list(node.output),
        )

        count += 1

    print("[DEBUG] Legalizer Cast node count:", count)


def ort_type_to_numpy_dtype(ort_type):
    import numpy as np

    mapping = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }

    return mapping.get(ort_type, None)


def align_inputs_to_ort_session_dtype(sess, feed_dict, verbose=False):
    """
    Cast numpy inputs to the dtype expected by ONNX Runtime session inputs.
    This avoids:
      Actual: tensor(float16), expected: tensor(float)
    """

    fixed = {}

    input_meta = {inp.name: inp for inp in sess.get_inputs()}

    for name, value in feed_dict.items():
        if name not in input_meta:
            fixed[name] = value
            continue

        expected_ort_type = input_meta[name].type
        expected_np_dtype = ort_type_to_numpy_dtype(expected_ort_type)

        if expected_np_dtype is None:
            fixed[name] = value
            continue

        if hasattr(value, "dtype") and value.dtype != expected_np_dtype:
            if verbose:
                print(
                    "[ORT_INPUT_DTYPE_FIX]",
                    name,
                    "actual=",
                    value.dtype,
                    "expected=",
                    expected_np_dtype,
                    "ort_type=",
                    expected_ort_type,
                )

            fixed[name] = value.astype(expected_np_dtype, copy=False)
        else:
            fixed[name] = value

    return fixed



def convert_decode_to_mixed_fp16_keep_sensitive_fp32(decode_fp32):
    """
    Convert decode FP32 ONNX to a mixed precision ONNX model.

    Strategy:
      - Most FP32 tensors / initializers are converted to FP16.
      - Sensitive ops are kept in FP32 by op_block_list.
      - ONNX input/output dtypes are preserved by keep_io_types=True.

    Intended benchmark:
      FP32 prefill on ORT CUDA
      mixed precision decode ONNX on ORT TensorRT EP

    This does not use TensorRT Python API layer.precision.
    """

    enable_mixed = os.environ.get("ENABLE_MIXED_FP16_DECODE", "1") == "1"
    rebuild_mixed = os.environ.get("REBUILD_MIXED_FP16_DECODE", "0") == "1"

    if not enable_mixed:
        print("[MIXED_FP16] Disabled by ENABLE_MIXED_FP16_DECODE=0")
        return None

    try:
        from onnxconverter_common import float16
    except Exception as e:
        print("[WARN] Cannot import onnxconverter_common.float16:", repr(e))
        return None

    decode_fp32 = Path(decode_fp32)

    mixed_dir = decode_fp32.parent / "mixed_fp16_keep_sensitive_fp32"
    mixed_dir.mkdir(parents=True, exist_ok=True)

    decode_mixed = mixed_dir / decode_fp32.name

    if decode_mixed.exists() and not rebuild_mixed:
        print("[SKIP] Mixed FP16 decode model already exists:", decode_mixed)
        return decode_mixed

    print("[MIXED_FP16] Convert decode FP32 ONNX to mixed precision ONNX")
    print("  src:", decode_fp32)
    print("  dst:", decode_mixed)

    model = onnx.load(str(decode_fp32))

    sensitive_op_block_list = [
        # Fused normalization ops.
        "LayerNormalization",
        "SkipLayerNormalization",
        "SimplifiedLayerNormalization",
        "RMSNormalization",

        # Attention probability path.
        "Softmax",

        # Decomposed LayerNorm / RMSNorm patterns.
        "ReduceMean",
        "Pow",
        "Sqrt",
        "Div",

        # Important:
        # Residual connections often merge an FP16 branch and an FP32 branch after
        # LayerNorm/Softmax. If Add is left unblocked, ONNX may produce:
        #   Add(FP16, FP32)
        # which is invalid.
        #
        # Keeping Add in FP32 lets the converter insert Casts around residual adds.
        "Add",
        "Sub",
        "Mul",
        "Gemm",
        # New:
        # KV cache concat can become Concat(FP32 past, FP16 new).
        "Concat",
        "MatMul",
    ]

    FORCE_FP32_OPS = {
    "LayerNormalization",
    "SkipLayerNormalization",
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "Softmax",
    }



    print("[MIXED_FP16] Keep these op types in FP32:")
    for op in sensitive_op_block_list:
        print("  -", op)

    # Optional statistics before conversion.
    op_counts = {}
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    print("[MIXED_FP16] Source decode ONNX op counts for sensitive ops:")
    for op in sensitive_op_block_list:
        print(f"  {op}: {op_counts.get(op, 0)}")

 
    # Important:
    # convert_float_to_float16 + op_block_list may leave invalid patterns such as:
    #   Add(FP16, FP32)
    # ONNX binary ops require both inputs to have the same dtype.
    # So we run a post-pass to insert Casts where needed.
    mixed_model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=True,
        op_block_list=sensitive_op_block_list,
    )

    mixed_model = legalize_mixed_float_same_dtype_ops(
        mixed_model,
        same_dtype_ops=SAME_DTYPE_OPS,
        same_dtype_input_groups=SAME_DTYPE_INPUT_GROUPS,
        force_fp32_ops=FORCE_FP32_OPS,
        tie_prefer_fp16=True,
        verbose=True,
    )

    mixed_model = clear_intermediate_value_info(mixed_model)

    try:
        mixed_model = onnx.shape_inference.infer_shapes(mixed_model)
        print("[MIXED_FP16] Shape inference after first legalize passed.")
    except Exception as e:
        print("[WARN] Shape inference after first legalize failed:", repr(e))

    mixed_model = legalize_mixed_float_same_dtype_ops(
        mixed_model,
        same_dtype_ops=SAME_DTYPE_OPS,
        same_dtype_input_groups=SAME_DTYPE_INPUT_GROUPS,
        force_fp32_ops=FORCE_FP32_OPS,
        tie_prefer_fp16=True,
        verbose=True,
    )

    # Final clear. Do not run shape_inference after this.
    mixed_model = clear_intermediate_value_info(mixed_model)

    # Extra fix: remove stale dtype annotations and fix Cast output annotations.
    mixed_model = force_fix_cast_output_type_annotations(mixed_model, verbose=True)

    # Hard fix:
    # Rename legalizer Cast outputs to fresh final names.
    mixed_model = final_rename_legalizer_cast_outputs(mixed_model, verbose=True)
    debug_print_legalizer_cast_nodes(mixed_model)


    # Clear/fix again after final rename.
    # Do NOT run shape_inference after this.
    mixed_model = clear_intermediate_value_info(mixed_model)
    mixed_model = force_fix_cast_output_type_annotations(mixed_model, verbose=True)

    # Optional debug: print all legalizer Cast nodes after final rename.
    # If final_rename_legalizer_cast_outputs worked, outputs should look like:
    #   __final_mixedfp16_cast_out_..._fp16
    # not:
    #   InsertedPrecisionFreeCast___mixedfp16_legalizer_...
    debug_print_legalizer_cast_nodes(mixed_model)

    try:
        check_duplicate_node_outputs(mixed_model)
        onnx.checker.check_model(mixed_model)

        print("[MIXED_FP16] ONNX checker passed.")
    except Exception as e:
        print("[ERROR] ONNX checker failed before save:", repr(e))
        raise

    onnx.save(mixed_model, str(decode_mixed))
    print("[MIXED_FP16] Saved:", decode_mixed)

    try:
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
        print("[MIXED_FP16] ORT available providers:", available_providers)

        # Do NOT use CPUExecutionProvider to validate mixed FP16 model.
        # ORT CPU may internally insert InsertedPrecisionFreeCast_* nodes
        # and fail on valid mixed-fp16 graphs.
        preferred_providers = []

        if "TensorrtExecutionProvider" in available_providers:
            preferred_providers.append("TensorrtExecutionProvider")

        if "CUDAExecutionProvider" in available_providers:
            preferred_providers.append("CUDAExecutionProvider")

        if "ROCMExecutionProvider" in available_providers:
            preferred_providers.append("ROCMExecutionProvider")

        if "DmlExecutionProvider" in available_providers:
            preferred_providers.append("DmlExecutionProvider")

        if preferred_providers:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

            _ = ort.InferenceSession(
                str(decode_mixed),
                sess_options=sess_options,
                providers=preferred_providers,
            )

            print(
                "[MIXED_FP16] ORT mixed-FP16 load test passed with providers:",
                preferred_providers,
            )

        else:
            print(
                "[WARN] Skip ORT CPU load test for mixed FP16 model. "
                "CPUExecutionProvider may insert InsertedPrecisionFreeCast_* "
                "and fail even when ONNX checker passes."
            )

    except Exception as e:
        print("[ERROR] Mixed ONNX ORT non-CPU load test failed:", repr(e))
        raise



    return decode_mixed


class CalibrationReader:
    def __init__(self, model_path, num_batches=8):
        self.model_path = model_path
        self.num_batches = num_batches
        self.idx = 0
        self.inputs, _ = inspect_onnx(model_path)
        self.input_names = [x[0] for x in self.inputs]
        # 保留原来的 rng，但我们会针对不同输入做特殊处理
        self.rng = np.random.default_rng(SEED + 123) 

    def rewind(self):
        self.idx = 0

    def _concrete_shape(self, shape, name=None, is_decode=True):
        # ... (保持原样) ...
        pass # 保持原代码不变

    def get_next(self):
        if self.idx >= self.num_batches:
            return None
        self.idx += 1
        feeds = {}
        is_decode = any(is_past_name(n) for n in self.input_names)

        # --- 模拟输入参数 ---
        # 通常 Embedding 维度是 768，我们模拟一个常见的均值和标准差
        # 对于 DistilGPT2，我们可以用截断正态分布模拟激活值
        DUMMY_MEAN = 0.0
        DUMMY_STD = 0.5 
        
        for name, shape, elem_type in self.inputs:
            lname = name.lower()
            etype = str(elem_type).lower()
            
            # --- 1. 处理 input_ids (必须是整数 ID) ---
            if "input_ids" in lname:
                # 必须是 int64，且数值在 [0, VOCAB_SIZE) 范围内
                # 不要用 random.normal，要用 integers
                size = (BATCH, 1) if is_decode else (BATCH, PROMPT_LEN)
                feeds[name] = self.rng.integers(0, VOCAB_SIZE, size=size, dtype=np.int64)
            
            # --- 2. 处理 attention_mask 和 position_ids ---
            elif "attention_mask" in lname:
                # 注意力掩码通常是 0 或 1
                size = (BATCH, PROMPT_LEN + 1) if is_decode else (BATCH, PROMPT_LEN)
                feeds[name] = self.rng.integers(0, 2, size=size, dtype=np.int64)
            
            elif "position_ids" in lname:
                # 位置 ID 是递增的整数
                if is_decode:
                    val = PROMPT_LEN # 假设当前是第 PROMPT_LEN 步
                else:
                    val = PROMPT_LEN - 1
                feeds[name] = np.full((BATCH, 1), val, dtype=np.int64)
            
            # --- 3. 处理 Past KV (如果是 Decode 输入) ---
            elif is_past_name(name):
                # KV Cache 通常是 float32
                # DistilGPT2: [batch, 12, past_len, 64]
                # 用截断正态分布模拟，限制在 [-2, 2] 之间，避免离群值导致量化失败
                past_len = PROMPT_LEN if is_decode else 0
                arr = self.rng.normal(DUMMY_MEAN, DUMMY_STD, size=(BATCH, 12, past_len, 64)).astype(np.float32)
                # 截断到 -2 ~ 2
                arr = np.clip(arr, -2.0, 2.0)
                feeds[name] = arr
            
            # --- 4. 处理其他未知输入 (兜底) ---
            else:
                concrete = self._concrete_shape(shape, name=name, is_decode=is_decode)
                # 如果是浮点型，用 clip 正态分布；如果是整型，用 0/1
                if "float" in etype:
                    arr = self.rng.normal(DUMMY_MEAN, DUMMY_STD, size=concrete).astype(np.float32)
                    arr = np.clip(arr, -3.0, 3.0) # 防止出现极大值
                    feeds[name] = arr
                else:
                    # 假设是 int64 等
                    feeds[name] = np.ones(concrete, dtype=np.int64)
        
        return feeds

    def get_next(self):
        if self.idx >= self.num_batches:
            return None

        self.idx += 1

        feeds = {}
        is_decode = any(is_past_name(n) for n in self.input_names)

        # 对 decode-only calibration，固定用一个合法 decode step：
        # input_ids      [BATCH, 1]
        # attention_mask [BATCH, PROMPT_LEN + 1]
        # position_ids   [BATCH, 1], value=PROMPT_LEN
        # past_kv        [BATCH, 12, PROMPT_LEN, 64]
        decode_seq_len = 1
        past_len = PROMPT_LEN
        total_len = past_len + decode_seq_len

        for name, shape, elem_type in self.inputs:
            lname = name.lower()
            etype = str(elem_type).lower()

            if "input_ids" in lname:
                if is_decode:
                    feeds[name] = self.rng.integers(
                        0,
                        VOCAB_SIZE,
                        size=(BATCH, decode_seq_len),
                        dtype=np.int64,
                    )
                else:
                    feeds[name] = self.rng.integers(
                        0,
                        VOCAB_SIZE,
                        size=(BATCH, PROMPT_LEN),
                        dtype=np.int64,
                    )

            elif "attention_mask" in lname:
                if is_decode:
                    feeds[name] = np.ones((BATCH, total_len), dtype=np.int64)
                else:
                    feeds[name] = np.ones((BATCH, PROMPT_LEN), dtype=np.int64)

            elif "position_ids" in lname:
                # 关键修复：
                # position_ids 必须是 int64，不能走 float32 fallback。
                if is_decode:
                    feeds[name] = np.full(
                        (BATCH, decode_seq_len),
                        past_len,
                        dtype=np.int64,
                    )
                else:
                    feeds[name] = np.arange(PROMPT_LEN, dtype=np.int64)[None, :].repeat(BATCH, axis=0)

            elif is_past_name(name):
                # DistilGPT2 past kv:
                # [batch, num_heads, past_sequence_length, head_dim]
                # [4, 12, 64, 64]
                if len(shape) == 4:
                    feeds[name] = self.rng.standard_normal(
                        (BATCH, 12, past_len, 64),
                        dtype=np.float32,
                    )
                else:
                    concrete = self._concrete_shape(shape, name=name, is_decode=is_decode)
                    feeds[name] = self.rng.standard_normal(
                        concrete,
                        dtype=np.float32,
                    )

            else:
                # 按 elem_type 做兜底，避免 int64 输入被错误生成为 float32。
                concrete = self._concrete_shape(shape, name=name, is_decode=is_decode)

                if "int64" in etype:
                    feeds[name] = np.ones(concrete, dtype=np.int64)
                elif "int32" in etype:
                    feeds[name] = np.ones(concrete, dtype=np.int32)
                elif "bool" in etype:
                    feeds[name] = np.ones(concrete, dtype=np.bool_)
                elif "float16" in etype:
                    feeds[name] = self.rng.standard_normal(concrete).astype(np.float16)
                else:
                    feeds[name] = self.rng.standard_normal(concrete).astype(np.float32)

        return feeds


def quantize_models_to_int8_qdq(prefill_fp32, decode_fp32):
    if not MAKE_INT8:
        return None, None
    INT8_DIR.mkdir(parents=True, exist_ok=True)
    prefill_int8 = INT8_DIR / prefill_fp32.name
    decode_int8 = INT8_DIR / decode_fp32.name
    if prefill_int8.exists() and decode_int8.exists():
        print("[SKIP] INT8 QDQ models already exist.")
        return prefill_int8, decode_int8

    try:
        from onnxruntime.quantization import (
            quantize_static,
            QuantFormat,
            QuantType,
            CalibrationMethod,
        )
    except Exception as e:
        print("[WARN] Cannot import onnxruntime.quantization:", repr(e))
        return None, None

    # 注意：
    # 这里做的是通用 QDQ 静态量化。对 TensorRT 来说不保证一次成功。
    # 如果 TensorRT parser 不接受某些 QDQ pattern，需要再 patch。
    for src, dst in [(prefill_fp32, prefill_int8), (decode_fp32, decode_int8)]:
        print(f"[INT8-QDQ] quantizing {src} -> {dst}")
        
        # === 修改开始 ===
        # 1. 使用我们修复后的 CalibrationReader
        reader = CalibrationReader(src, num_batches=8)
        
        # 2. 修改 quantize_static 参数
        try:
            quantize_static(
                model_input=str(src),
                model_output=str(dst),
                calibration_data_reader=reader,

                # TensorRT 推荐 QDQ
                quant_format=QuantFormat.QDQ,

                # 关键修复 1：
                # 不要用 QUInt8 activation。
                # TensorRT GPU QDQ 更稳的是 signed INT8 symmetric。
                activation_type=QuantType.QInt8,
                weight_type=QuantType.QInt8,

                # 先用 MinMax，最简单稳定。
                calibrate_method=CalibrationMethod.MinMax,

                # 关键修复 2：
                # 先关闭 per_channel，避免在 activation/input QDQ 上出现 axis=1。
                # 你现在报错节点里 QuantizeLinear 带 axis=1：
                # attribute { name: "axis" i: 1 }
                # 对 TensorRT parser 更不友好。
                per_channel=False,

                reduce_range=False,

                extra_options={
                    # 关键修复 3：
                    # activation 必须 symmetric，zero point 才会是 0。
                    "ActivationSymmetric": True,

                    # weight 也保持 symmetric。
                    "WeightSymmetric": True,
                    # 关键：不要量化 bias
                    "QuantizeBias": False,
                    # 先不要强行给 weight 加额外 QDQ pair，减少 TensorRT parser 压力。
                    "AddQDQPairToWeight": False,

                    # 先关闭 DedicatedQDQPair，尽量生成简单 QDQ 图。
                    "DedicatedQDQPair": False,

                    # 如果你的 ORT 版本支持这个选项，可以保留；
                    # 不支持会报 unknown option，再删掉。
                    "ForceQuantizeNoInputCheck": False,
                },
            )
        # === 修改结束 ===
            
        except Exception as e:
            print("[WARN] INT8 quantization failed for", src, repr(e))
            return None, None
    return prefill_int8, decode_int8



def get_session(model_path, providers, provider_options=None, disable_ort_opt=False, profile_prefix=None):
    so = ort.SessionOptions()

    if disable_ort_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        graph_opt_level = "ORT_DISABLE_ALL"
    else:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        graph_opt_level = "ORT_ENABLE_ALL"

    if ENABLE_ORT_PROFILING:
        so.enable_profiling = True
        if profile_prefix is not None:
            so.profile_file_prefix = profile_prefix

    t0 = time.perf_counter()

    if provider_options is None:
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=providers,
        )
    else:
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=providers,
            provider_options=provider_options,
        )

    t1 = time.perf_counter()

    meta = {
        "session_create_ms": (t1 - t0) * 1000.0,
        "graph_optimization_level": graph_opt_level,
        "profiling_enabled": ENABLE_ORT_PROFILING,
        "profile_file": None,
    }

    return sess, meta


def get_io_names(sess):
    input_names = [x.name for x in sess.get_inputs()]
    output_names = [x.name for x in sess.get_outputs()]

    logits_outputs = [n for n in output_names if "logits" in n.lower()]
    if logits_outputs:
        logits_name = logits_outputs[0]
    else:
        logits_name = output_names[0]

    past_inputs = sorted([n for n in input_names if is_past_name(n)], key=natural_key)
    present_outputs = sorted([n for n in output_names if is_present_name(n)], key=natural_key)

    return input_names, output_names, logits_name, past_inputs, present_outputs


def pick_next_token_from_logits(logits):
    # logits shape:
    # prefill: [B, prompt_len, vocab]
    # decode:  [B, 1, vocab]
    # 只取 last-token logits
    if logits.ndim == 3:
        last_logits = logits[:, -1, :]
    elif logits.ndim == 2:
        last_logits = logits
    else:
        raise RuntimeError(f"Unexpected logits shape: {logits.shape}")

    next_token = np.argmax(last_logits, axis=-1).astype(np.int64)
    return next_token.reshape(BATCH, 1), last_logits
def run_one_generation(
    prefill_sess,
    decode_sess,
    prompt_ids,
    prompt_mask,
    debug=True,
    return_arrays=False,
    trace_enabled=False,
    forced_next_tokens=None,
):
    """
    trace_enabled:
        True 时返回每一步 logits 和 next_token，用于 correctness benchmark。

    forced_next_tokens:
        None: 正常 greedy 生成。
        list/tuple: 强制每一步使用指定 token。
            forced_next_tokens[0] 对应 prefill 后生成的第一个 token。
            forced_next_tokens[1] 对应 decode step=0 后生成的 token。
            forced_next_tokens[2] 对应 decode step=1 后生成的 token。
            ...
    """

    def _normalize_forced_token(tok, batch):
        """
        将 forced token 统一成 shape [batch, 1], dtype int64。
        支持 tok 是:
          - int
          - np.ndarray shape [batch, 1]
          - np.ndarray shape [batch]
          - list
        """
        tok = np.asarray(tok, dtype=np.int64)

        if tok.ndim == 0:
            tok = tok.reshape(1, 1).repeat(batch, axis=0)
        elif tok.ndim == 1:
            tok = tok.reshape(-1, 1)
        elif tok.ndim == 2:
            pass
        else:
            raise ValueError(f"Unexpected forced token shape: {tok.shape}")

        if tok.shape[0] == 1 and batch > 1:
            tok = tok.repeat(batch, axis=0)

        if tok.shape != (batch, 1):
            raise ValueError(f"Forced token shape mismatch: got {tok.shape}, expected {(batch, 1)}")

        return tok.astype(np.int64)

    pre_in_names, pre_out_names, pre_logits_name, pre_past_inputs, pre_present_outputs = get_io_names(prefill_sess)
    dec_in_names, dec_out_names, dec_logits_name, dec_past_inputs, dec_present_outputs = get_io_names(decode_sess)

    batch = int(prompt_ids.shape[0])
    prompt_len = int(prompt_ids.shape[1])

    trace_logits = []
    trace_next_tokens = []

    # -------------------------
    # 1. Prefill once
    # -------------------------
    prefill_feeds = {}

    # Optimum with-past model needs empty past during prefill.
    empty_past = make_empty_past_feeds(prefill_sess, batch)

    for name in pre_in_names:
        lname = name.lower()

        if "input_ids" in lname:
            prefill_feeds[name] = prompt_ids

        elif "attention_mask" in lname:
            prefill_feeds[name] = prompt_mask

        elif "position_ids" in lname:
            prefill_feeds[name] = np.arange(prompt_len, dtype=np.int64).reshape(1, prompt_len).repeat(batch, axis=0)

        elif is_past_name(name):
            prefill_feeds[name] = empty_past[name]

        else:
            raise RuntimeError(f"Unexpected prefill input: {name}")


    if MEMCPY_BYTES_DIAG:
        _summarize_numpy_mapping_bytes("prefill_feeds", prefill_feeds)

    prefill_output_names = [o.name for o in prefill_sess.get_outputs()]
    
    t0 = time.perf_counter()
    pre_outputs = prefill_sess.run(None, prefill_feeds)
    t1 = time.perf_counter()
    prefill_ms = (t1 - t0) * 1000.0


    if MEMCPY_BYTES_DIAG:
        _summarize_numpy_outputs_bytes("prefill_outputs", prefill_output_names, pre_outputs)




    pre_out_dict = dict(zip(pre_out_names, pre_outputs))
    pre_logits = pre_out_dict[pre_logits_name]

    # Prefill 后产生第一个 token
    greedy_next_token, last_logits = pick_next_token_from_logits(pre_logits)

    if forced_next_tokens is not None:
        if len(forced_next_tokens) < 1:
            raise ValueError("forced_next_tokens is not None but empty.")
        next_token = _normalize_forced_token(forced_next_tokens[0], batch)
    else:
        next_token = greedy_next_token

    if trace_enabled:
        trace_logits.append(np.asarray(pre_logits).copy())
        trace_next_tokens.append(next_token.copy())

    if len(pre_present_outputs) == 0:
        raise RuntimeError("Prefill model has no present_key_values outputs.")

    present_values = [pre_out_dict[n] for n in pre_present_outputs]

    if len(dec_past_inputs) != len(present_values):
        raise RuntimeError(
            f"Mismatch decode past inputs vs prefill present outputs: "
            f"{len(dec_past_inputs)} vs {len(present_values)}"
        )

    generated_tokens = [next_token.copy()]
    decode_times = []

    # 当前 KV 长度等于 prompt_len
    # 每次 decode 输入 1 个 token，输出 present 长度 +1
    for step in range(GENERATE_LEN):
        past_seq_len = max(
            int(v.shape[2])
            for v in present_values
            if hasattr(v, "shape") and len(v.shape) >= 3
        )

        decode_seq_len = int(next_token.shape[1])
        total_seq_len = past_seq_len + decode_seq_len

        feeds = {}

        for name in dec_in_names:
            lname = name.lower()

            if "input_ids" in lname:
                feeds[name] = next_token

            elif "attention_mask" in lname:
                feeds[name] = np.ones((batch, total_seq_len), dtype=np.int64)

            elif "position_ids" in lname:
                pos = np.array([[past_seq_len]], dtype=np.int64).repeat(batch, axis=0)
                feeds[name] = pos

            elif is_past_name(name):
                pass

            else:
                raise RuntimeError(f"Unexpected decode input: {name}")

        for past_name, past_val in zip(dec_past_inputs, present_values):
            feeds[past_name] = past_val

        # Important:
        # Align feed dtypes to what decode_sess really expects.
        # For mixed_fp16_keep_io_types=True models, past_key_values may still be tensor(float),
        # even if internally the model uses fp16.
        feeds = align_inputs_to_ort_session_dtype(
            decode_sess,
            feeds,
            verbose=(debug and step < 5),
        )

        if debug and step < 5:
            print(
                "[DEBUG_DECODE]",
                "step=", step,
                "next_token.shape=", getattr(next_token, "shape", None),
                "attention_mask.shape=", getattr(feeds.get("attention_mask", None), "shape", None),
                "position_ids.shape=", getattr(feeds.get("position_ids", None), "shape", None),
                "past0.shape=", getattr(present_values[0], "shape", None),
                "past0.dtype=", getattr(present_values[0], "dtype", None),
                "feed_past0.dtype=", getattr(feeds.get(dec_past_inputs[0], None), "dtype", None) if dec_past_inputs else None,
                "past_seq_len=", past_seq_len,
                "decode_seq_len=", decode_seq_len,
                "total_seq_len=", total_seq_len,
                flush=True,
            )

        if MEMCPY_BYTES_DIAG and step == 0:
            _summarize_numpy_mapping_bytes("decode_feeds_step0", feeds)

        decode_output_names = [o.name for o in decode_sess.get_outputs()]
        d0 = time.perf_counter()
        dec_outputs = decode_sess.run(None, feeds)
        d1 = time.perf_counter()
        decode_times.append((d1 - d0) * 1000.0)

        if MEMCPY_BYTES_DIAG and step == 0:
            _summarize_numpy_outputs_bytes("decode_outputs_step0", decode_output_names, dec_outputs)





        dec_out_dict = dict(zip(dec_out_names, dec_outputs))
        dec_logits = dec_out_dict[dec_logits_name]

        # Decode 后产生下一个 token
        greedy_next_token, last_logits = pick_next_token_from_logits(dec_logits)

        forced_index = step + 1
        if forced_next_tokens is not None and forced_index < len(forced_next_tokens):
            next_token = _normalize_forced_token(forced_next_tokens[forced_index], batch)
        else:
            next_token = greedy_next_token

        if trace_enabled:
            trace_logits.append(np.asarray(dec_logits).copy())
            trace_next_tokens.append(next_token.copy())

        generated_tokens.append(next_token.copy())

        present_values = [dec_out_dict[n] for n in dec_present_outputs]

    generated = np.concatenate(generated_tokens, axis=1)

    result = {
        "prefill_ms": prefill_ms,
        "decode_times_ms": decode_times,
        "decode_total_ms": float(np.sum(decode_times)),
        "decode_avg_ms_per_token": float(np.mean(decode_times)),
        "decode_p50_ms_per_token": float(np.percentile(decode_times, 50)),
        "decode_p90_ms_per_token": float(np.percentile(decode_times, 90)),
        "decode_p95_ms_per_token": float(np.percentile(decode_times, 95)),
        "decode_p99_ms_per_token": float(np.percentile(decode_times, 99)),
        "end_to_end_ms": float(prefill_ms + np.sum(decode_times)),
        "generated_shape": list(generated.shape),
        "generated_first_row_first16": generated[0, :16].tolist(),
        "last_logits_shape": list(last_logits.shape),
    }

    if trace_enabled:
        result["trace_logits"] = trace_logits
        result["trace_next_tokens"] = trace_next_tokens

    if return_arrays:
        result["generated_array"] = generated
        result["last_logits_array"] = last_logits.astype(np.float32)

    return result

def _safe_case_name(name):
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("|", "_")
        .replace(" ", "_")
    )

def _tokenize_one_prompt(tokenizer, prompt):
    """
    Tokenize one real prompt for fixed-shape ONNX model.

    当前 ONNX prefill_model 是固定 shape 导出的：
        batch = BATCH 
        prompt_len = PROMPT_LEN

    所以真实 prompt 必须变成：
        input_ids.shape      == (BATCH , PROMPT_LEN)
        attention_mask.shape == (BATCH , PROMPT_LEN)

    """

    import numpy as np

    # GPT2/distilgpt2 默认没有 pad token。
    # padding 时用 eos token 作为 pad token。
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 对 GPT 类模型，left padding 更合适。
    # 这样 logits[:, -1, :] 对应真实 prompt 的最后一个 token。
    tokenizer.padding_side = "left"

    encoded = tokenizer(
        prompt,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=PROMPT_LEN,
    )

    input_ids_1 = encoded["input_ids"].astype(np.int64)          # (1, PROMPT_LEN)
    attention_mask_1 = encoded["attention_mask"].astype(np.int64) # (1, PROMPT_LEN)

    assert input_ids_1.shape == (1, PROMPT_LEN), f"bad input_ids_1 shape: {input_ids_1.shape}"
    assert attention_mask_1.shape == (1, PROMPT_LEN), f"bad attention_mask_1 shape: {attention_mask_1.shape}"

    # 关键：复制成固定 batch size。
    input_ids = np.repeat(input_ids_1, BATCH , axis=0)
    attention_mask = np.repeat(attention_mask_1, BATCH , axis=0)

    assert input_ids.shape == (BATCH , PROMPT_LEN), f"bad input_ids shape: {input_ids.shape}"
    assert attention_mask.shape == (BATCH , PROMPT_LEN), f"bad attention_mask shape: {attention_mask.shape}"

    return input_ids, attention_mask



def _get_case_sessions(session_map, case_name):
    if case_name not in session_map:
        raise KeyError(
            f"case_name not found in session_map: {case_name}. "
            f"Available cases: {list(session_map.keys())}"
        )

    item = session_map[case_name]

    if isinstance(item, dict):
        prefill_sess = item["prefill"]
        decode_sess = item["decode"]
    elif isinstance(item, (tuple, list)) and len(item) == 2:
        prefill_sess, decode_sess = item
    else:
        raise ValueError(
            f"Unsupported session_map item for {case_name}: {type(item)}. "
            f"Use dict {{'prefill': ..., 'decode': ...}} or tuple (prefill_sess, decode_sess)."
        )

    return prefill_sess, decode_sess



def run_real_prompt_correctness_benchmark(
    prompts_path,
    tokenizer,
    session_map,
    baseline_case_name="FP32_KV_CUDA",
    candidate_case_names=None,
    max_new_tokens=64,
    limit=None,
    mode="locked",
    output_dir_prefix="correctness_real_prompts",
    debug=False,
):
    """
    真实业务 prompt correctness benchmark。

    参数:
        prompts_path:
            real_prompts.jsonl 路径。

        tokenizer:
            HuggingFace tokenizer。

        session_map:
            case_name 到 prefill/decode session 的映射。

            支持:
                {
                    "FP32_KV_CUDA": {
                        "prefill": prefill_sess,
                        "decode": decode_sess,
                    }
                }

            或:
                {
                    "FP32_KV_CUDA": (prefill_sess, decode_sess)
                }

        baseline_case_name:
            baseline case，建议 FP32_KV_CUDA。

        candidate_case_names:
            candidate case 列表。

        max_new_tokens:
            总生成 token 数。
            注意：你的 run_one_generation 逻辑是：
                prefill 产生 1 个 token
                decode loop 产生 GENERATE_LEN 个 token
            所以这里会自动设置：
                GENERATE_LEN = max_new_tokens - 1

        mode:
            locked:
                candidate 每一步强制使用 baseline 生成的 token。
                用于比较同一上下文下 logits 的数值差异。
            free:
                candidate 自己生成。
                用于观察真实自由生成是否跑偏。

        output_dir_prefix:
            输出文件名前缀。

        debug:
            是否打开 run_one_generation 的 debug。
    """

    if candidate_case_names is None:
        candidate_case_names = [
            "FP32_PREFILL_CUDA_DECODE_TRT_FP32_DECODE_ONLY",
            "FP32_PREFILL_CUDA_DECODE_TRT_FP16_DECODE_ONLY",
            "FP32_PREFILL_CUDA_DECODE_TRT_MIXED_FP16_KEEP_SENSITIVE_FP32_DECODE_ONLY",
        ]

    if mode not in ("locked", "free"):
        raise ValueError(f"Unsupported correctness mode: {mode}. Use 'locked' or 'free'.")

    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    # ------------------------------------------------------------
    # 重要：
    # 你的 run_one_generation 使用全局 GENERATE_LEN。
    # 由于 prefill 后已经生成第一个 token，
    # decode loop 应该跑 max_new_tokens - 1 次。
    # ------------------------------------------------------------
    global GENERATE_LEN
    old_generate_len = GENERATE_LEN
    GENERATE_LEN = int(max_new_tokens) - 1

    print("[CORRECTNESS] Set GENERATE_LEN =", GENERATE_LEN)
    print("[CORRECTNESS] max_new_tokens =", max_new_tokens)

    try:
        prompts = load_real_prompts_jsonl(prompts_path, limit=limit)

        print("[CORRECTNESS] prompts:", len(prompts))
        print("[CORRECTNESS] baseline:", baseline_case_name)
        print("[CORRECTNESS] candidates:", candidate_case_names)
        print("[CORRECTNESS] mode:", mode)

        baseline_prefill_sess, baseline_decode_sess = _get_case_sessions(
            session_map,
            baseline_case_name,
        )

        all_results = {}

        for candidate_case_name in candidate_case_names:
            print("\n" + "=" * 100)
            print("[CORRECTNESS] candidate:", candidate_case_name)
            print("=" * 100)

            candidate_prefill_sess, candidate_decode_sess = _get_case_sessions(
                session_map,
                candidate_case_name,
            )

            prompt_summaries = []
            all_step_rows = []

            for i, item in enumerate(prompts):
                prompt_id = item.get("id", f"prompt_{i}")
                category = item.get("category", "unknown")
                prompt = item["prompt"]

                print(
                    f"[CORRECTNESS] {i + 1}/{len(prompts)} "
                    f"id={prompt_id} category={category}",
                    flush=True,
                )

                prompt_ids, prompt_mask = _tokenize_one_prompt(tokenizer, prompt)

                # ------------------------------------------------------------
                # 1. baseline 正常 greedy 生成，并记录每步 logits/token
                # ------------------------------------------------------------
                ref_trace = run_one_generation(
                    prefill_sess=baseline_prefill_sess,
                    decode_sess=baseline_decode_sess,
                    prompt_ids=prompt_ids,
                    prompt_mask=prompt_mask,
                    debug=debug,
                    return_arrays=True,
                    trace_enabled=True,
                    forced_next_tokens=None,
                )

                # ------------------------------------------------------------
                # 2. candidate 生成
                #
                # locked:
                #   candidate 每一步强制吃 baseline 的 token。
                #
                # free:
                #   candidate 自己 greedy 生成。
                # ------------------------------------------------------------
                if mode == "locked":
                    forced_next_tokens = ref_trace["trace_next_tokens"]
                else:
                    forced_next_tokens = None

                cand_trace = run_one_generation(
                    prefill_sess=candidate_prefill_sess,
                    decode_sess=candidate_decode_sess,
                    prompt_ids=prompt_ids,
                    prompt_mask=prompt_mask,
                    debug=debug,
                    return_arrays=True,
                    trace_enabled=True,
                    forced_next_tokens=forced_next_tokens,
                )

                # ------------------------------------------------------------
                # 3. logits correctness 对比
                # ------------------------------------------------------------
                prompt_summary, step_rows = compare_generation_traces(
                    ref_trace=ref_trace,
                    cand_trace=cand_trace,
                    tokenizer=tokenizer,
                    prompt_id=prompt_id,
                    category=category,
                    prompt=prompt,
                    topk=5,
                )

                # 可选：保存自由生成 token 序列，方便排查
                if "generated_array" in ref_trace:
                    prompt_summary["ref_generated_first_row"] = ref_trace["generated_array"][0].tolist()

                if "generated_array" in cand_trace:
                    prompt_summary["cand_generated_first_row"] = cand_trace["generated_array"][0].tolist()

                prompt_summaries.append(prompt_summary)
                all_step_rows.extend(step_rows)

                print(
                    "[CORRECTNESS_PROMPT]",
                    "id=", prompt_id,
                    "top1_match_rate=", prompt_summary["top1_match_rate"],
                    "top5_contains_rate=", prompt_summary["top5_contains_rate"],
                    "cosine_mean=", prompt_summary["cosine_mean"],
                    "cosine_min=", prompt_summary["cosine_min"],
                    "first_mismatch_pos=", prompt_summary["first_mismatch_pos"],
                    flush=True,
                )

            # ------------------------------------------------------------
            # 4. 全局聚合
            # ------------------------------------------------------------
            global_summary = aggregate_correctness_summaries(
                prompt_summaries,
                all_step_rows,
            )

            safe_baseline = _safe_case_name(baseline_case_name)
            safe_candidate = _safe_case_name(candidate_case_name)

            output_prefix = (
                f"{output_dir_prefix}_"
                f"{mode}_"
                f"{safe_baseline}_VS_{safe_candidate}"
            )

            save_correctness_outputs(
                output_prefix=output_prefix,
                global_summary=global_summary,
                prompt_summaries=prompt_summaries,
                step_rows=all_step_rows,
            )

            print("\n[CORRECTNESS_GLOBAL_SUMMARY]")
            print(json.dumps(global_summary, ensure_ascii=False, indent=2))

            all_results[candidate_case_name] = {
                "global_summary": global_summary,
                "prompt_summaries": prompt_summaries,
                "step_rows": all_step_rows,
            }

        return all_results

    finally:
        # 跑完恢复原来的 GENERATE_LEN，避免影响你原来的性能 benchmark
        GENERATE_LEN = old_generate_len
        print("[CORRECTNESS] Restore GENERATE_LEN =", GENERATE_LEN)




def summarize_generation_runs(runs):
    prefill = np.array([r["prefill_ms"] for r in runs], dtype=np.float64)
    decode_total = np.array([r["decode_total_ms"] for r in runs], dtype=np.float64)
    decode_avg = np.array([r["decode_avg_ms_per_token"] for r in runs], dtype=np.float64)
    e2e = np.array([r["end_to_end_ms"] for r in runs], dtype=np.float64)

    total_decode_tokens = BATCH * GENERATE_LEN

    return {
        "prefill_ms_avg": float(np.mean(prefill)),
        "prefill_ms_p50": float(np.percentile(prefill, 50)),
        "prefill_ms_p95": float(np.percentile(prefill, 95)),

        "decode_total_ms_avg": float(np.mean(decode_total)),
        "decode_ms_per_token_avg": float(np.mean(decode_avg)),
        "decode_ms_per_token_p50": float(np.percentile(decode_avg, 50)),
        "decode_ms_per_token_p95": float(np.percentile(decode_avg, 95)),

        "end_to_end_ms_avg": float(np.mean(e2e)),
        "end_to_end_ms_p50": float(np.percentile(e2e, 50)),
        "end_to_end_ms_p95": float(np.percentile(e2e, 95)),

        "decode_tokens_per_s_per_sequence": float(1000.0 / np.mean(decode_avg)),
        "decode_tokens_per_s_total_batch": float(total_decode_tokens * 1000.0 / np.mean(decode_total)),

        "e2e_generated_tokens_per_s_total_batch": float(total_decode_tokens * 1000.0 / np.mean(e2e)),
    }

# =========================
# 新增：ONNX CPU baseline correctness / provider / profiling / deployment analysis
# =========================

def compare_logits_np(current_logits, baseline_logits):
    """
    Compare current backend logits against ONNX CPU baseline logits.
    """
    if current_logits is None or baseline_logits is None:
        return {
            "baseline_compare_available": False,
            "baseline_compare_error": "Missing logits.",
        }

    a = np.asarray(current_logits, dtype=np.float32)
    b = np.asarray(baseline_logits, dtype=np.float32)

    if a.shape != b.shape:
        return {
            "baseline_compare_available": False,
            "baseline_compare_error": f"Shape mismatch: current={a.shape}, baseline={b.shape}",
        }

    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))

    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)

    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    if denom == 0.0:
        cosine = None
    else:
        cosine = float(np.dot(a_flat, b_flat) / denom)

    current_top1 = np.argmax(a, axis=-1)
    baseline_top1 = np.argmax(b, axis=-1)
    top1_match = bool(np.all(current_top1 == baseline_top1))

    k = 5
    current_top5 = np.argsort(a, axis=-1)[:, -k:]
    baseline_top5 = np.argsort(b, axis=-1)[:, -k:]

    overlaps = []
    for i in range(a.shape[0]):
        overlaps.append(
            len(set(current_top5[i].tolist()) & set(baseline_top5[i].tolist())) / float(k)
        )

    top5_overlap_avg = float(np.mean(overlaps))

    return {
        "baseline_compare_available": True,
        "baseline_max_abs_diff": max_abs,
        "baseline_mean_abs_diff": mean_abs,
        "baseline_cosine_similarity": cosine,
        "baseline_top1_match": top1_match,
        "baseline_top5_overlap_avg": top5_overlap_avg,
    }


def compare_generated_np(current_generated, baseline_generated):
    """
    Compare generated token ids against ONNX CPU baseline generated token ids.
    """
    if current_generated is None or baseline_generated is None:
        return {
            "generated_compare_available": False,
            "generated_compare_error": "Missing generated tokens.",
        }

    a = np.asarray(current_generated, dtype=np.int64)
    b = np.asarray(baseline_generated, dtype=np.int64)

    if a.shape != b.shape:
        return {
            "generated_compare_available": False,
            "generated_compare_error": f"Shape mismatch: current={a.shape}, baseline={b.shape}",
        }

    exact_match = bool(np.array_equal(a, b))
    mismatch_count = int(np.sum(a != b))

    prefix_match_len = 0
    for t in range(a.shape[1]):
        if np.all(a[:, t] == b[:, t]):
            prefix_match_len += 1
        else:
            break

    return {
        "generated_compare_available": True,
        "generated_exact_match": exact_match,
        "generated_token_mismatch_count": mismatch_count,
        "generated_prefix_match_len": int(prefix_match_len),
    }


def run_onnx_cpu_baseline_correctness(
    name,
    prefill_model,
    decode_model,
    current_prefill_sess,
    current_decode_sess,
    prompt_ids,
    prompt_mask,
    disable_ort_opt=False,
):
    """
    Correctness reference:
      same exported ONNX model + CPUExecutionProvider.

    This avoids PyTorch/HF online loading and guarantees that current backend and
    baseline use the same ONNX weights.
    """
    if not ENABLE_ONNX_CPU_BASELINE_CORRECTNESS:
        return {
            "baseline_correctness_enabled": False,
            "baseline_compare_available": False,
            "baseline_compare_error": "Disabled by ENABLE_ONNX_CPU_BASELINE_CORRECTNESS=0",
        }

    try:
        print("[BASELINE] Running current backend correctness sample:", name)

        current_run = run_one_generation(
            current_prefill_sess,
            current_decode_sess,
            prompt_ids,
            prompt_mask,
            debug=False,
            return_arrays=True,
        )

        print("[BASELINE] Creating ONNX CPU baseline sessions.")

        safe_case_name = re.sub(r"[^A-Za-z0-9_]+", "_", name)

        baseline_prefill_sess, baseline_pre_meta = get_session(
            prefill_model,
            providers=["CPUExecutionProvider"],
            provider_options=[{}],
            disable_ort_opt=disable_ort_opt,
            profile_prefix=f"ort_profile_{safe_case_name}_baseline_cpu_prefill",
        )

        baseline_decode_sess, baseline_dec_meta = get_session(
            decode_model,
            providers=["CPUExecutionProvider"],
            provider_options=[{}],
            disable_ort_opt=disable_ort_opt,
            profile_prefix=f"ort_profile_{safe_case_name}_baseline_cpu_decode",
        )

        baseline_active_prefill = baseline_prefill_sess.get_providers()
        baseline_active_decode = baseline_decode_sess.get_providers()

        print("[BASELINE] CPU baseline prefill active providers:", baseline_active_prefill)
        print("[BASELINE] CPU baseline decode  active providers:", baseline_active_decode)

        baseline_run = run_one_generation(
            baseline_prefill_sess,
            baseline_decode_sess,
            prompt_ids,
            prompt_mask,
            debug=False,
            return_arrays=True,
        )

        logits_cmp = compare_logits_np(
            current_run.get("last_logits_array"),
            baseline_run.get("last_logits_array"),
        )

        gen_cmp = compare_generated_np(
            current_run.get("generated_array"),
            baseline_run.get("generated_array"),
        )

        baseline_pre_profile_file = None
        baseline_dec_profile_file = None

        if ENABLE_ORT_PROFILING:
            try:
                baseline_pre_profile_file = baseline_prefill_sess.end_profiling()
            except Exception as e:
                print("[WARN] baseline prefill end_profiling failed:", repr(e))

            try:
                baseline_dec_profile_file = baseline_decode_sess.end_profiling()
            except Exception as e:
                print("[WARN] baseline decode end_profiling failed:", repr(e))

        return {
            "baseline_correctness_enabled": True,
            "baseline_name": "ONNX_FP32_CPU",
            "baseline_note": (
                "Numerical correctness is evaluated against the same exported ONNX models "
                "running on CPUExecutionProvider. This avoids PyTorch/HuggingFace online loading "
                "and guarantees identical ONNX weights across compared backends."
            ),

            "baseline_prefill_active_providers": baseline_active_prefill,
            "baseline_decode_active_providers": baseline_active_decode,
            "baseline_prefill_session_create_ms": baseline_pre_meta.get("session_create_ms"),
            "baseline_decode_session_create_ms": baseline_dec_meta.get("session_create_ms"),
            "baseline_prefill_profile_file": baseline_pre_profile_file,
            "baseline_decode_profile_file": baseline_dec_profile_file,

            "current_generated_first_row_first16_correctness_run": current_run.get("generated_first_row_first16"),
            "baseline_generated_first_row_first16": baseline_run.get("generated_first_row_first16"),

            **logits_cmp,
            **gen_cmp,
        }

    except Exception as e:
        return {
            "baseline_correctness_enabled": True,
            "baseline_name": "ONNX_FP32_CPU",
            "baseline_compare_available": False,
            "baseline_compare_error": repr(e),
            "baseline_compare_traceback": traceback.format_exc(),
        }
def debug_print_session_map(session_map):
    print("\n[SESSION_MAP_DEBUG]")
    print("num cases:", len(session_map))

    for case_name, item in session_map.items():
        print("-" * 100)
        print("case:", case_name)

        if isinstance(item, dict):
            prefill_sess = item.get("prefill")
            decode_sess = item.get("decode")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            prefill_sess, decode_sess = item
        else:
            print("unsupported item:", type(item))
            continue

        print("prefill_sess type:", type(prefill_sess))
        print("decode_sess type:", type(decode_sess))

        try:
            print("prefill providers:", prefill_sess.get_providers())
        except Exception as e:
            print("prefill providers error:", repr(e))

        try:
            print("decode providers:", decode_sess.get_providers())
        except Exception as e:
            print("decode providers error:", repr(e))

        if isinstance(item, dict):
            print("prefill_model:", item.get("prefill_model"))
            print("decode_model:", item.get("decode_model"))



def analyze_provider_behavior(name, requested_prefill, requested_decode, active_prefill, active_decode):
    active_prefill = active_prefill or []
    active_decode = active_decode or []

    trt_enabled = "TensorrtExecutionProvider" in active_decode or "TensorrtExecutionProvider" in active_prefill
    cuda_enabled = "CUDAExecutionProvider" in active_decode or "CUDAExecutionProvider" in active_prefill
    cpu_fallback_enabled = "CPUExecutionProvider" in active_decode or "CPUExecutionProvider" in active_prefill

    requested_trt = (
        "TensorrtExecutionProvider" in (requested_prefill or [])
        or "TensorrtExecutionProvider" in (requested_decode or [])
    )
    requested_cuda = (
        "CUDAExecutionProvider" in (requested_prefill or [])
        or "CUDAExecutionProvider" in (requested_decode or [])
    )

    fallback_risk = "Low"

    if requested_trt and cpu_fallback_enabled:
        fallback_risk = "Medium"
    elif requested_cuda and cpu_fallback_enabled:
        fallback_risk = "Medium"
    elif cpu_fallback_enabled and (requested_cuda or requested_trt):
        fallback_risk = "Medium"

    if "TRT" in name.upper() and not trt_enabled:
        fallback_risk = "High"

    return {
        "trt_enabled": trt_enabled,
        "cuda_enabled": cuda_enabled,
        "cpu_fallback_enabled": cpu_fallback_enabled,
        "provider_fallback_risk": fallback_risk,
        "provider_behavior_note": (
            "Active providers indicate which EPs are available to the session. "
            "ONNX Runtime may still partition the graph and fall back for unsupported nodes."
        ),
    }


def analyze_memory_transfer_overhead(name, active_prefill, active_decode):
    active_prefill = active_prefill or []
    active_decode = active_decode or []

    uses_gpu = (
        "CUDAExecutionProvider" in active_prefill
        or "CUDAExecutionProvider" in active_decode
        or "TensorrtExecutionProvider" in active_prefill
        or "TensorrtExecutionProvider" in active_decode
    )

    uses_cpu_fallback = (
        "CPUExecutionProvider" in active_prefill
        or "CPUExecutionProvider" in active_decode
    )

    if not uses_gpu:
        risk = "Low"
        note = "CPU-only execution, no host-device transfer overhead."
    elif uses_gpu and uses_cpu_fallback:
        risk = "Medium"
        note = (
            "GPU execution with CPU fallback available. ORT may insert Memcpy nodes "
            "when tensors cross device boundaries. This is especially relevant for decode loops."
        )
    else:
        risk = "Low-Medium"
        note = "GPU execution without explicit CPU fallback risk, but input/output host-device transfers still exist."

    return {
        "memory_transfer_risk": risk,
        "memory_transfer_note": note,
        "memcpy_nodes_auto_detected": None,
        "memcpy_profile_events": None,
    }


def parse_ort_profile_for_memcpy(profile_file):
    """
    Parse ORT profiling JSON file and count events containing 'Memcpy'.
    """
    if not profile_file:
        return {
            "profile_file": None,
            "memcpy_profile_events": None,
            "memcpy_nodes_auto_detected": None,
        }

    try:
        with open(profile_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        names = []

        if isinstance(data, list):
            for ev in data:
                s = json.dumps(ev)
                if "Memcpy" in s or "memcpy" in s:
                    count += 1
                    name = ev.get("name", "")
                    if name:
                        names.append(name)

        return {
            "profile_file": profile_file,
            "memcpy_profile_events": int(count),
            "memcpy_nodes_auto_detected": int(count) if count > 0 else 0,
            "memcpy_profile_event_names_first10": names[:10],
        }

    except Exception as e:
        return {
            "profile_file": profile_file,
            "memcpy_profile_events": None,
            "memcpy_nodes_auto_detected": None,
            "profile_parse_error": repr(e),
        }


def analyze_graph_optimization(disable_ort_opt, pre_meta, dec_meta):
    if disable_ort_opt:
        level = "ORT_DISABLE_ALL"
    else:
        level = "ORT_ENABLE_ALL"

    return {
        "graph_optimization_level": level,
        "prefill_graph_optimization_level": pre_meta.get("graph_optimization_level") if isinstance(pre_meta, dict) else level,
        "decode_graph_optimization_level": dec_meta.get("graph_optimization_level") if isinstance(dec_meta, dict) else level,
        "graph_optimization_note": (
            "ORT graph optimization can improve FP32 CPU/CUDA performance. "
            "For TensorRT decode-only, the original FP32 ONNX graph is preserved and TensorRT performs FP16 engine optimization internally."
        ),
    }


def analyze_deployment_complexity(name):
    upper = name.upper()

    if "CPU" in upper and "CUDA" not in upper and "TRT" not in upper:
        return {
            "calibration_required": False,
            "graph_conversion_required": False,
            "trt_profile_required": False,
            "deployment_complexity": "Low",
            "deployment_complexity_note": "FP32 CPU baseline. No calibration or graph conversion required.",
        }

    if "CUDA" in upper and "TRT" not in upper:
        return {
            "calibration_required": False,
            "graph_conversion_required": False,
            "trt_profile_required": False,
            "deployment_complexity": "Low-Medium",
            "deployment_complexity_note": "FP32 CUDA baseline. No calibration or graph conversion required, but GPU runtime and possible fallback behavior should be checked.",
        }

    if "TRT" in upper:
        return {
            "calibration_required": False,
            "graph_conversion_required": False,
            "trt_profile_required": True,
            "deployment_complexity": "Medium",
            "deployment_complexity_note": "TensorRT FP16 decode-only. No INT8 calibration or FP16 ONNX conversion required, but TensorRT dynamic shape profiles and engine cache are required.",
        }

    return {
        "calibration_required": False,
        "graph_conversion_required": False,
        "trt_profile_required": False,
        "deployment_complexity": "Unknown",
        "deployment_complexity_note": "Unclassified path.",
    }




def build_trt_profile_options(prefill_or_decode, cache_dir, int8=False, fp16=True):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    opts = {
        "trt_engine_cache_enable": "True",
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": "True",

        "trt_builder_optimization_level": str(TRT_BUILDER_LEVEL),
        "trt_max_workspace_size": str(TRT_WORKSPACE_BYTES),
    }

    if fp16:
        opts["trt_fp16_enable"] = "True"
    else:
        opts["trt_fp16_enable"] = "False"

    if int8:
        opts["trt_int8_enable"] = "True"
    else:
        opts["trt_int8_enable"] = "False"

    if prefill_or_decode == "prefill":
        # 这个保留给 full TRT case，但默认不建议跑。
        # 当前 Optimum with-past 单模型 prefill 还需要 past_key_values profile，
        # 所以 full TRT prefill 默认可能失败。
        opts["trt_profile_min_shapes"] = (
            f"input_ids:{BATCH}x{PROMPT_LEN},"
            f"attention_mask:{BATCH}x{PROMPT_LEN}"
        )
        opts["trt_profile_opt_shapes"] = (
            f"input_ids:{BATCH}x{PROMPT_LEN},"
            f"attention_mask:{BATCH}x{PROMPT_LEN}"
        )
        opts["trt_profile_max_shapes"] = (
            f"input_ids:{BATCH}x{PROMPT_LEN},"
            f"attention_mask:{BATCH}x{PROMPT_LEN}"
        )

    else:
        # decode-only:
        #
        # step 0:
        #   past_len = PROMPT_LEN
        #   total_len = PROMPT_LEN + 1
        #
        # step GENERATE_LEN - 1:
        #   past_len = PROMPT_LEN + GENERATE_LEN - 1
        #   total_len = PROMPT_LEN + GENERATE_LEN
        min_past = PROMPT_LEN
        opt_past = PROMPT_LEN + max(1, GENERATE_LEN // 2)
        max_past = PROMPT_LEN + GENERATE_LEN - 1

        min_total = min_past + 1
        opt_total = opt_past + 1
        max_total = max_past + 1

        opts["_decode_profile_numbers"] = {
            "min_total": min_total,
            "opt_total": opt_total,
            "max_total": max_total,
            "min_past": min_past,
            "opt_past": opt_past,
            "max_past": max_past,
        }

    return opts




def complete_decode_trt_profiles(opts, decode_model_path):
    """
    Complete TensorRT dynamic shape profiles for decode-only.

    Decode actual shapes:
      input_ids:      [B, 1]
      position_ids:   [B, 1]
      attention_mask: [B, past_seq_len + 1]
      past KV:        [B, 12, past_seq_len, 64]

    For PROMPT_LEN=64, GENERATE_LEN=64:
      step 0:
        past_len=64
        attention_len=65
      step 63:
        past_len=127
        attention_len=128
    """
    inputs, _ = inspect_onnx(decode_model_path)

    nums = opts.pop("_decode_profile_numbers", None)
    if nums is None:
        return opts

    min_total = nums["min_total"]
    opt_total = nums["opt_total"]
    max_total = nums["max_total"]

    min_past = nums["min_past"]
    opt_past = nums["opt_past"]
    max_past = nums["max_past"]

    min_items = []
    opt_items = []
    max_items = []

    for name, shape, elem_type in inputs:
        lname = name.lower()

        if "input_ids" in lname:
            min_items.append(f"{name}:{BATCH}x1")
            opt_items.append(f"{name}:{BATCH}x1")
            max_items.append(f"{name}:{BATCH}x1")

        elif "position_ids" in lname:
            min_items.append(f"{name}:{BATCH}x1")
            opt_items.append(f"{name}:{BATCH}x1")
            max_items.append(f"{name}:{BATCH}x1")

        elif "attention_mask" in lname:
            min_items.append(f"{name}:{BATCH}x{min_total}")
            opt_items.append(f"{name}:{BATCH}x{opt_total}")
            max_items.append(f"{name}:{BATCH}x{max_total}")

        elif is_past_name(name):
            # DistilGPT2 / GPT2 common KV shape:
            # [batch, num_heads, past_sequence_length, head_dim]
            #
            # For distilgpt2:
            #   num_heads = 12
            #   head_dim  = 64
            #
            # Try reading static dims from ONNX first.
            num_heads = 12
            head_dim = 64

            if len(shape) == 4:
                if isinstance(shape[1], int):
                    num_heads = shape[1]
                if isinstance(shape[3], int):
                    head_dim = shape[3]

            min_items.append(f"{name}:{BATCH}x{num_heads}x{min_past}x{head_dim}")
            opt_items.append(f"{name}:{BATCH}x{num_heads}x{opt_past}x{head_dim}")
            max_items.append(f"{name}:{BATCH}x{num_heads}x{max_past}x{head_dim}")

        else:
            # 如果将来模型多了动态输入，先显式报出来，避免 TRT profile 缺项。
            print("[WARN] Unhandled decode input for TRT profile:", name, shape)

    opts["trt_profile_min_shapes"] = ",".join(min_items)
    opts["trt_profile_opt_shapes"] = ",".join(opt_items)
    opts["trt_profile_max_shapes"] = ",".join(max_items)

    print("[TRT-DECODE-ONLY] profile min:")
    print(" ", opts["trt_profile_min_shapes"])
    print("[TRT-DECODE-ONLY] profile opt:")
    print(" ", opts["trt_profile_opt_shapes"])
    print("[TRT-DECODE-ONLY] profile max:")
    print(" ", opts["trt_profile_max_shapes"])

    return opts


def benchmark_case(
    name,
    prefill_model,
    decode_model,
    providers,
    provider_options=None,
    disable_ort_opt=False,
    prefill_providers=None,
    decode_providers=None,
    prefill_provider_options=None,
    decode_provider_options=None,
):
    print("=" * 100)
    print("CASE:", name)
    print("PREFILL:", prefill_model)
    print("DECODE :", decode_model)

    if prefill_providers is None:
        prefill_providers = providers
    if decode_providers is None:
        decode_providers = providers

    if prefill_provider_options is None and decode_provider_options is None:
        if provider_options is None:
            pre_provider_options = None
            dec_provider_options = None
        elif (
            len(providers) == 3
            and providers[0] == "TensorrtExecutionProvider"
            and len(provider_options) == 4
        ):
            pre_provider_options = [provider_options[0], provider_options[2], provider_options[3]]
            dec_provider_options = [provider_options[1], provider_options[2], provider_options[3]]
        else:
            pre_provider_options = provider_options
            dec_provider_options = provider_options
    else:
        pre_provider_options = prefill_provider_options
        dec_provider_options = decode_provider_options

    print("PREFILL PROVIDERS:", prefill_providers)
    print("DECODE  PROVIDERS:", decode_providers)
    print("DISABLE_ORT_OPT:", disable_ort_opt)

    prompt_ids, prompt_mask = make_prompt_inputs()

    try:
        safe_case_name = re.sub(r"[^A-Za-z0-9_]+", "_", name)

        prefill_sess, pre_meta = get_session(
            prefill_model,
            prefill_providers,
            pre_provider_options,
            disable_ort_opt=disable_ort_opt,
            profile_prefix=f"ort_profile_{safe_case_name}_prefill",
        )

        decode_sess, dec_meta = get_session(
            decode_model,
            decode_providers,
            dec_provider_options,
            disable_ort_opt=disable_ort_opt,
            profile_prefix=f"ort_profile_{safe_case_name}_decode",
        )

        pre_create_ms = pre_meta["session_create_ms"]
        dec_create_ms = dec_meta["session_create_ms"]

        prefill_active = prefill_sess.get_providers()
        decode_active = decode_sess.get_providers()

        print("prefill active providers:", prefill_active)
        print("decode  active providers:", decode_active)

        # ------------------------------------------------------------
        # 新增：保存 session，给 correctness benchmark 复用
        # ------------------------------------------------------------
        if KEEP_CORRECTNESS_SESSIONS:
            CORRECTNESS_SESSION_MAP[name] = {
                "prefill": prefill_sess,
                "decode": decode_sess,
                "prefill_model": str(prefill_model),
                "decode_model": str(decode_model),
                "prefill_active_providers": prefill_active,
                "decode_active_providers": decode_active,
            }

            print("[CORRECTNESS_SESSION_MAP] saved case:", name)
            print("[CORRECTNESS_SESSION_MAP] current cases:", list(CORRECTNESS_SESSION_MAP.keys()))


        # TRT 检查逻辑：
        if "TRT" in name.upper():
            if "DECODE_ONLY" in name.upper() or "PREFILL_CUDA_DECODE_TRT" in name.upper():
                if "TensorrtExecutionProvider" not in decode_active:
                    raise RuntimeError("Decode TensorRTExecutionProvider is not active.")
            else:
                if "TensorrtExecutionProvider" not in prefill_active:
                    raise RuntimeError("Prefill TensorRTExecutionProvider is not active.")
                if "TensorrtExecutionProvider" not in decode_active:
                    raise RuntimeError("Decode TensorRTExecutionProvider is not active.")

        print("Prefill inputs:")
        for x in prefill_sess.get_inputs():
            print(" ", x.name, x.shape, x.type)
        print("Prefill outputs:")
        for x in prefill_sess.get_outputs()[:8]:
            print(" ", x.name, x.shape, x.type)
        print("Decode inputs:")
        for x in decode_sess.get_inputs()[:16]:
            print(" ", x.name, x.shape, x.type)
        print("Decode outputs:")
        for x in decode_sess.get_outputs()[:8]:
            print(" ", x.name, x.shape, x.type)

 
        # -------------------------
        # Numerical correctness against ONNX CPU baseline
        # -------------------------
        correctness = run_onnx_cpu_baseline_correctness(
            name=name,
            prefill_model=prefill_model,
            decode_model=decode_model,
            current_prefill_sess=prefill_sess,
            current_decode_sess=decode_sess,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            disable_ort_opt=disable_ort_opt,
        )


        # -------------------------
        # Warmup
        # -------------------------
        for _ in range(WARMUP):
            run_one_generation(
                prefill_sess,
                decode_sess,
                prompt_ids,
                prompt_mask,
                debug=True,
                return_arrays=False,
            )

        # -------------------------
        # Benchmark iterations
        # -------------------------
        runs = []
        for _ in range(ITERS):
            runs.append(
                run_one_generation(
                    prefill_sess,
                    decode_sess,
                    prompt_ids,
                    prompt_mask,
                    debug=False,
                    return_arrays=False,
                )
            )

        summary = summarize_generation_runs(runs)

        provider_analysis = analyze_provider_behavior(
            name,
            prefill_providers,
            decode_providers,
            prefill_active,
            decode_active,
        )

        memory_analysis = analyze_memory_transfer_overhead(
            name,
            prefill_active,
            decode_active,
        )

        graph_analysis = analyze_graph_optimization(
            disable_ort_opt,
            pre_meta,
            dec_meta,
        )

        deployment_analysis = analyze_deployment_complexity(name)

        pre_profile_file = None
        dec_profile_file = None

        if ENABLE_ORT_PROFILING:
            try:
                pre_profile_file = prefill_sess.end_profiling()
            except Exception as e:
                pre_profile_file = None
                print("[WARN] prefill end_profiling failed:", repr(e))

            try:
                dec_profile_file = decode_sess.end_profiling()
            except Exception as e:
                dec_profile_file = None
                print("[WARN] decode end_profiling failed:", repr(e))

        pre_profile_analysis = parse_ort_profile_for_memcpy(pre_profile_file)
        dec_profile_analysis = parse_ort_profile_for_memcpy(dec_profile_file)

        total_memcpy_events = None
        if pre_profile_analysis.get("memcpy_profile_events") is not None or dec_profile_analysis.get("memcpy_profile_events") is not None:
            total_memcpy_events = int(pre_profile_analysis.get("memcpy_profile_events") or 0) + int(dec_profile_analysis.get("memcpy_profile_events") or 0)

        result = {
            "name": name,
            "status": "OK",
            "prefill_model": str(prefill_model),
            "decode_model": str(decode_model),

            "requested_providers": providers,
            "requested_prefill_providers": prefill_providers,
            "requested_decode_providers": decode_providers,

            "prefill_active_providers": prefill_active,
            "decode_active_providers": decode_active,
            "disable_ort_opt": disable_ort_opt,

            "prefill_session_create_ms": pre_create_ms,
            "decode_session_create_ms": dec_create_ms,

            "warmup": WARMUP,
            "iters": ITERS,
            "seed": SEED,
            "batch": BATCH,
            "prompt_len": PROMPT_LEN,
            "generate_len": GENERATE_LEN,
            "vocab_size": VOCAB_SIZE,
            "input_ids_range": f"[0, {VOCAB_SIZE})",

            "generated_shape": runs[-1]["generated_shape"],
            "generated_first_row_first16": runs[-1]["generated_first_row_first16"],
            "last_logits_shape": runs[-1]["last_logits_shape"],

            # New evaluation dimensions
            **correctness,
            **provider_analysis,
            **memory_analysis,
            **graph_analysis,
            **deployment_analysis,

            "prefill_profile_file": pre_profile_file,
            "decode_profile_file": dec_profile_file,
            "prefill_memcpy_profile_events": pre_profile_analysis.get("memcpy_profile_events"),
            "decode_memcpy_profile_events": dec_profile_analysis.get("memcpy_profile_events"),
            "total_memcpy_profile_events": total_memcpy_events,

            **summary,
        }

        print("RESULT OK:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    except Exception as e:
        result = {
            "name": name,
            "status": "FAIL",
            "prefill_model": str(prefill_model),
            "decode_model": str(decode_model),
            "requested_providers": providers,
            "requested_prefill_providers": prefill_providers,
            "requested_decode_providers": decode_providers,
            "disable_ort_opt": disable_ort_opt,
            "error": repr(e),
            "traceback": traceback.format_exc(),

            # Failed case metadata
            **analyze_deployment_complexity(name),
        }

        print("RESULT FAIL:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

def write_results(results):
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    fields = [
        "name",
        "status",

        # Performance
        "prefill_ms_avg",
        "prefill_ms_p50",
        "prefill_ms_p95",
        "decode_total_ms_avg",
        "decode_ms_per_token_avg",
        "decode_ms_per_token_p50",
        "decode_ms_per_token_p95",
        "end_to_end_ms_avg",
        "end_to_end_ms_p50",
        "end_to_end_ms_p95",
        "decode_tokens_per_s_per_sequence",
        "decode_tokens_per_s_total_batch",
        "e2e_generated_tokens_per_s_total_batch",

        # Session / provider
        "prefill_session_create_ms",
        "decode_session_create_ms",
        "requested_prefill_providers",
        "requested_decode_providers",
        "prefill_active_providers",
        "decode_active_providers",
        "trt_enabled",
        "cuda_enabled",
        "cpu_fallback_enabled",
        "provider_fallback_risk",

        # Numerical correctness against ONNX CPU baseline
        "baseline_correctness_enabled",
        "baseline_name",
        "baseline_compare_available",
        "baseline_max_abs_diff",
        "baseline_mean_abs_diff",
        "baseline_cosine_similarity",
        "baseline_top1_match",
        "baseline_top5_overlap_avg",
        "generated_compare_available",
        "generated_exact_match",
        "generated_token_mismatch_count",
        "generated_prefix_match_len",
        "baseline_compare_error",

        # Memory transfer overhead
        "memory_transfer_risk",
        "memcpy_nodes_auto_detected",
        "prefill_memcpy_profile_events",
        "decode_memcpy_profile_events",
        "total_memcpy_profile_events",
        "memory_transfer_note",

        # Graph optimization
        "disable_ort_opt",
        "graph_optimization_level",
        "prefill_graph_optimization_level",
        "decode_graph_optimization_level",

        # Deployment complexity
        "calibration_required",
        "graph_conversion_required",
        "trt_profile_required",
        "deployment_complexity",
        "deployment_complexity_note",

        # Baseline session info
        "baseline_prefill_active_providers",
        "baseline_decode_active_providers",
        "baseline_prefill_session_create_ms",
        "baseline_decode_session_create_ms",

        # Misc
        "prefill_profile_file",
        "decode_profile_file",
        "baseline_prefill_profile_file",
        "baseline_decode_profile_file",
        "generated_shape",
        "generated_first_row_first16",
        "baseline_generated_first_row_first16",
        "error",
    ]

    with open(RESULT_CSV, "w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")

        for r in results:
            row = []
            for k in fields:
                v = r.get(k, "")
                if isinstance(v, list):
                    v = "|".join(map(str, v))
                elif isinstance(v, dict):
                    v = json.dumps(v, ensure_ascii=False)
                else:
                    v = str(v)
                v = v.replace("\n", " ").replace(",", ";")
                row.append(v)

            f.write(",".join(row) + "\n")

    print("=" * 100)
    print("Saved:")
    print(" ", RESULT_JSON)
    print(" ", RESULT_CSV)


def run_correctness_after_all_cases(tokenizer):
    print("\n" + "=" * 100)
    print("[CORRECTNESS] Preparing correctness benchmark")
    print("=" * 100)

    debug_print_session_map(CORRECTNESS_SESSION_MAP)

    available_cases = list(CORRECTNESS_SESSION_MAP.keys())
    print("[AVAILABLE_CORRECTNESS_CASES]", available_cases)

    baseline_case_name = "FP32_KV_CUDA"

    candidate_case_names = [
        "FP32_PREFILL_CUDA_DECODE_TRT_FP32_DECODE_ONLY",
        "FP32_PREFILL_CUDA_DECODE_TRT_FP16_DECODE_ONLY",
        "FP32_PREFILL_CUDA_DECODE_TRT_MIXED_FP16_KEEP_SENSITIVE_FP32_DECODE_ONLY",
    ]

    if baseline_case_name not in CORRECTNESS_SESSION_MAP:
        print("[CORRECTNESS][SKIP] baseline not found:", baseline_case_name)
        print("[CORRECTNESS][SKIP] available cases:", available_cases)
        return None

    existing_candidate_case_names = [
        x for x in candidate_case_names
        if x in CORRECTNESS_SESSION_MAP
    ]

    missing_candidate_case_names = [
        x for x in candidate_case_names
        if x not in CORRECTNESS_SESSION_MAP
    ]

    if missing_candidate_case_names:
        print("[CORRECTNESS][WARN] missing candidate cases:", missing_candidate_case_names)

    if not existing_candidate_case_names:
        print("[CORRECTNESS][SKIP] no candidate cases found.")
        print("[CORRECTNESS][SKIP] available cases:", available_cases)
        return None

    correctness_results_locked = run_real_prompt_correctness_benchmark(
        prompts_path="real_prompts.jsonl",
        tokenizer=tokenizer,
        session_map=CORRECTNESS_SESSION_MAP,
        baseline_case_name=baseline_case_name,
        candidate_case_names=existing_candidate_case_names,
        max_new_tokens=32,
        limit=3,
        mode="locked",
        output_dir_prefix="correctness_smoke_test",
        debug=False,
    )

    return correctness_results_locked
 


def main():
    print("ONNX Runtime:", ort.__version__)
    print("Available providers:", ort.get_available_providers())
    print("MODEL_ID:", MODEL_ID)
    print("SEED:", SEED)
    print("BATCH:", BATCH)
    print("PROMPT_LEN:", PROMPT_LEN)
    print("GENERATE_LEN:", GENERATE_LEN)
    print("VOCAB_SIZE:", VOCAB_SIZE)
    print("WARMUP:", WARMUP)
    print("ITERS:", ITERS)
    print("TRT_BUILDER_LEVEL:", TRT_BUILDER_LEVEL)
    print("TRT_WORKSPACE_MB:", TRT_WORKSPACE_MB)

    export_onnx_with_past()

    prefill_fp32, decode_fp32 = find_prefill_and_decode_models(ONNX_DIR)
    print("PREFILL FP32:", prefill_fp32)
    print("DECODE  FP32:", decode_fp32)

    # 本轮实验不再考虑 FP16 ONNX 全图转换和 INT8 QDQ
    prefill_fp16, decode_fp16 = None, None
    prefill_int8, decode_int8 = None, None

    print("[INFO] FP16 ONNX full graph conversion is disabled.")
    print("[INFO] INT8 QDQ quantization is disabled.")

    # Mixed precision decode ONNX:
    #   - prefill keeps FP32 ONNX on CUDA
    #   - decode uses mixed FP16/FP32 ONNX on TensorRT EP
    decode_mixed_fp16_keep_sensitive_fp32 = convert_decode_to_mixed_fp16_keep_sensitive_fp32(
        decode_fp32
    )
    print("DECODE MIXED FP16 KEEP SENSITIVE FP32:", decode_mixed_fp16_keep_sensitive_fp32)



    results = []
    available = ort.get_available_providers()
        # =========================
    # FP32 CPU baseline
    # =========================
    if "CPUExecutionProvider" in available:
        results.append(
            benchmark_case(
                name="FP32_KV_CPU",
                prefill_model=prefill_fp32,
                decode_model=decode_fp32,
                providers=["CPUExecutionProvider"],
                provider_options=[{}],
                disable_ort_opt=False,
            )
        )




    # =========================
    # FP32 CUDA
    # =========================
    if "CUDAExecutionProvider" in available:
        results.append(
            benchmark_case(
                name="FP32_KV_CUDA",
                prefill_model=prefill_fp32,
                decode_model=decode_fp32,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{}, {}],
                disable_ort_opt=False,
            )
        )

    # =========================
    # FP16 CUDA ONNX
    # =========================
    if prefill_fp16 and decode_fp16 and "CUDAExecutionProvider" in available:
        results.append(
            benchmark_case(
                name="FP16_KV_CUDA",
                prefill_model=prefill_fp16,
                decode_model=decode_fp16,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{}, {}],
                disable_ort_opt=False,
            )
        )

    # =========================
    # FP32 prefill CUDA + decode TensorRT FP16/FP32
    # =========================
    ENABLE_TRT_DECODE_ONLY = os.environ.get("ENABLE_TRT_DECODE_ONLY", "1") == "1"

    if ENABLE_TRT_DECODE_ONLY and "TensorrtExecutionProvider" in available and "CUDAExecutionProvider" in available:
        # ================================================================================================
        # Experiment 1:
        #   FP32 prefill on ORT CUDA
        #   FP32 decode on TensorRT
        #
        # Purpose:
        #   This is a diagnostic experiment used to distinguish:
        #     1. TensorRT graph/fusion/provider behavior difference
        #     2. FP16 precision difference
        #
        # If this case matches the FP32 CPU/CUDA baseline well, but TRT FP16 does not,
        # then the mismatch mainly comes from FP16 precision.
        # ================================================================================================
        dec_opts_trt_fp32 = build_trt_profile_options(
            "decode",
            "./trt_cache_kv_fp32_trt_fp32_decode_only",
            int8=False,
            fp16=False,
        )
        dec_opts_trt_fp32 = complete_decode_trt_profiles(dec_opts_trt_fp32, decode_fp32)

        results.append(
            benchmark_case(
                name="FP32_PREFILL_CUDA_DECODE_TRT_FP32_DECODE_ONLY",
                prefill_model=prefill_fp32,
                decode_model=decode_fp32,

                # Compatibility fields.
                # Keep this as CUDA/CPU because prefill path should not use TRT.
                providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[
                    {},
                    {},
                ],

                # Prefill: ORT CUDA FP32.
                prefill_providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                prefill_provider_options=[
                    {},
                    {},
                ],

                # Decode: TensorRT FP32.
                # Important:
                #   dec_opts_trt_fp32 has fp16=False.
                decode_providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                decode_provider_options=[
                    dec_opts_trt_fp32,
                    {},
                    {},
                ],

                disable_ort_opt=False,
            )
        )

        # ================================================================================================
        # Experiment 2:
        #   FP32 prefill on ORT CUDA
        #   FP16 decode on TensorRT
        #
        # This is the current fastest decode-only path.
        # Keep it so we can compare TRT FP32 vs TRT FP16 directly.
        # ================================================================================================
        dec_opts_trt_fp16 = build_trt_profile_options(
            "decode",
            "./trt_cache_kv_fp32_trt_fp16_decode_only",
            int8=False,
            fp16=True,
        )
        dec_opts_trt_fp16 = complete_decode_trt_profiles(dec_opts_trt_fp16, decode_fp32)

        results.append(
            benchmark_case(
                name="FP32_PREFILL_CUDA_DECODE_TRT_FP16_DECODE_ONLY",
                prefill_model=prefill_fp32,
                decode_model=decode_fp32,

                # Compatibility fields.
                providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[
                    {},
                    {},
                ],

                # Prefill: ORT CUDA FP32.
                prefill_providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                prefill_provider_options=[
                    {},
                    {},
                ],

                # Decode: TensorRT FP16.
                # Important:
                #   decode_model is still decode_fp32 ONNX.
                #   TensorRT EP internally builds an FP16 engine because fp16=True.
                decode_providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                decode_provider_options=[
                    dec_opts_trt_fp16,
                    {},
                    {},
                ],

                disable_ort_opt=False,
            )
        )

        # ================================================================================================
        # Experiment 3:
        #   FP32 prefill on ORT CUDA
        #   mixed precision decode ONNX on TensorRT
        #
        # Mixed ONNX strategy:
        #   - Most FP32 tensors / weights are converted to FP16.
        #   - Sensitive ops such as LayerNorm / Softmax / ReduceMean / Pow / Sqrt / Div
        #     are kept in FP32 by onnxconverter-common op_block_list.
        #
        # Purpose:
        #   Try to recover most of TRT FP16 speed while improving numerical stability
        #   compared with pure TRT FP16.
        # ================================================================================================
        if decode_mixed_fp16_keep_sensitive_fp32 is not None:
            dec_opts_trt_mixed = build_trt_profile_options(
                "decode",
                "./trt_cache_kv_fp32_trt_mixed_fp16_keep_sensitive_fp32_decode_only",
                int8=False,
                fp16=True,
            )
            dec_opts_trt_mixed = complete_decode_trt_profiles(
                dec_opts_trt_mixed,
                decode_mixed_fp16_keep_sensitive_fp32,
            )

            results.append(
                benchmark_case(
                    name="FP32_PREFILL_CUDA_DECODE_TRT_MIXED_FP16_KEEP_SENSITIVE_FP32_DECODE_ONLY",
                    prefill_model=prefill_fp32,
                    decode_model=decode_mixed_fp16_keep_sensitive_fp32,

                    # Compatibility fields.
                    providers=[
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                    provider_options=[
                        {},
                        {},
                    ],

                    # Prefill: ORT CUDA FP32.
                    prefill_providers=[
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                    prefill_provider_options=[
                        {},
                        {},
                    ],

                    # Decode: TensorRT EP with mixed precision ONNX.
                    # Important:
                    #   decode_model is mixed FP16/FP32 ONNX.
                    #   TensorRT EP fp16=True allows FP16 tactics where legal.
                    decode_providers=[
                        "TensorrtExecutionProvider",
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                    decode_provider_options=[
                        dec_opts_trt_mixed,
                        {},
                        {},
                    ],

                    disable_ort_opt=False,
                )
            )



    # =========================
    # Optional: old full TensorRT case
    # =========================
    #
    # 默认关闭。这个 case 会尝试 prefill + decode 都走 TRT。
    # 对 Optimum with-past 单模型，prefill 需要 past_len=0，容易失败。
    ENABLE_TRT_FULL = os.environ.get("ENABLE_TRT_FULL", "0") == "1"

    if ENABLE_TRT_FULL and "TensorrtExecutionProvider" in available:
        pre_opts = build_trt_profile_options(
            "prefill",
            "./trt_cache_kv_fp32_trt_fp16_prefill",
            int8=False,
            fp16=True,
        )
        dec_opts = build_trt_profile_options(
            "decode",
            "./trt_cache_kv_fp32_trt_fp16_decode",
            int8=False,
            fp16=True,
        )
        dec_opts = complete_decode_trt_profiles(dec_opts, decode_fp32)

        results.append(
            benchmark_case(
                name="FP32_MODEL_KV_TRT_FP16_FULL",
                prefill_model=prefill_fp32,
                decode_model=decode_fp32,
                providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[pre_opts, dec_opts, {}, {}],
                disable_ort_opt=False,
            )
        )


    # =========================
    # INT8 QDQ CUDA
    # =========================
    if prefill_int8 and decode_int8 and "CUDAExecutionProvider" in available:
        results.append(
            benchmark_case(
                name="INT8_QDQ_KV_CUDA",
                prefill_model=prefill_int8,
                decode_model=decode_int8,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{}, {}],
                disable_ort_opt=True,
            )
        )

    # =========================
    # INT8 QDQ TensorRT
    # =========================
    if prefill_int8 and decode_int8 and "TensorrtExecutionProvider" in available:
        pre_opts = build_trt_profile_options(
            "prefill",
            "./trt_cache_kv_int8_qdq_prefill",
            int8=True,
            fp16=True,
        )
        dec_opts = build_trt_profile_options(
            "decode",
            "./trt_cache_kv_int8_qdq_decode",
            int8=True,
            fp16=True,
        )
        dec_opts = complete_decode_trt_profiles(dec_opts, decode_int8)

        results.append(
            benchmark_case(
                name="INT8_QDQ_KV_TRT",
                prefill_model=prefill_int8,
                decode_model=decode_int8,
                providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[pre_opts, dec_opts, {}, {}],
                disable_ort_opt=True,
            )
        )

    from transformers import AutoTokenizer

    TOKENIZER_DIR = "/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2"

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_DIR,
        local_files_only=True,
    )

    run_correctness_after_all_cases(tokenizer)

    write_results(results)

    print("=" * 100)
    print("SUMMARY")
    ok = [r for r in results if r.get("status") == "OK"]
    ok = sorted(ok, key=lambda x: x.get("end_to_end_ms_avg", 1e30))
    for r in ok:
        print(
            f"{r['name']:28s} "
            f"prefill={r['prefill_ms_avg']:.3f} ms  "
            f"decode/token={r['decode_ms_per_token_avg']:.3f} ms  "
            f"decode tok/s batch={r['decode_tokens_per_s_total_batch']:.1f}  "
            f"e2e={r['end_to_end_ms_avg']:.3f} ms  "
            f"e2e tok/s batch={r['e2e_generated_tokens_per_s_total_batch']:.1f}"
        )

    fail = [r for r in results if r.get("status") != "OK"]
    if fail:
        print("=" * 100)
        print("FAILED CASES")
        for r in fail:
            print(r["name"], "=>", r.get("error"))

def make_empty_past_feeds(sess, batch):
    """
    For Optimum GPT2 with-past ONNX:
      past_key_values.i.key/value shape:
        [batch_size, num_heads, past_sequence_length, head_dim]

    Prefill uses past_sequence_length = 0.
    """
    feeds = {}

    for x in sess.get_inputs():
        name = x.name
        if not is_past_name(name):
            continue

        shape = list(x.shape)

        # distilgpt2:
        #   [batch_size, 12, past_sequence_length, 64]
        if len(shape) != 4:
            raise RuntimeError(f"Unexpected past input rank for {name}: {shape}")

        num_heads = shape[1]
        head_dim = shape[3]

        if not isinstance(num_heads, int):
            num_heads = 12
        if not isinstance(head_dim, int):
            head_dim = 64

        feeds[name] = np.zeros((batch, num_heads, 0, head_dim), dtype=np.float32)

    return feeds


if __name__ == "__main__":
    main()
