"""Block-32 symmetric Q4_0 STE fake quantizer matching ggml quantize_row_q4_0_ref.

Reference formula from ggml ``quantize_row_q4_0_ref``:
    For each block of 32 weights x[0..31]:
        max_abs_idx = argmax(|x|)
        maxv = x[max_abs_idx]          # signed element with largest magnitude
        d = fp16(maxv / -8.0)          # stored scale in FP16
        id = (d != 0) ? 1.0 / d : 0.0
        q_i = clamp(int(x_i * id + 8.5), 0, 15)
        x_deq_i = (q_i - 8) * d

Notice that x_i * id is guaranteed to lie in [-8.0, +8.0] (up to FP16 rounding of d),
so ``x_i * id + 8.5`` is >= 0.5 and C truncation matches ``torch.trunc``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

Q4_0_BLOCK_SIZE = 32
DEFAULT_Q4_0_PROJECTION_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def quantize_dequantize_q4_0(
    weight: torch.Tensor, block_size: int = Q4_0_BLOCK_SIZE
) -> torch.Tensor:
    """Compute exact block-32 Q4_0 dequantized tensor matching ggml FP16 scale storage."""

    if weight.shape[-1] % block_size != 0:
        raise ValueError(
            f"last dimension {weight.shape[-1]} must be divisible by block_size={block_size}"
        )
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w_fp32 = weight.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    max_idx = w_fp32.abs().argmax(dim=-1, keepdim=True)
    maxv = w_fp32.gather(dim=-1, index=max_idx)
    d = (maxv / -8.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.trunc(w_fp32 * inv_d + 8.5), 0.0, 15.0)
    w_deq = (q - 8.0) * d
    return w_deq.reshape(orig_shape).to(orig_dtype)


def fake_quant_q4_0_weight(weight: torch.Tensor, block_size: int = Q4_0_BLOCK_SIZE) -> torch.Tensor:
    """Straight-through estimator (STE) wrapper around ``quantize_dequantize_q4_0``."""

    w_q = quantize_dequantize_q4_0(weight, block_size=block_size)
    return weight + (w_q - weight).detach()


class Q40Linear(nn.Module):
    """Drop-in nn.Linear wrapper applying block-32 Q4_0 STE fake quant to weights."""

    def __init__(self, linear: nn.Linear, block_size: int = Q4_0_BLOCK_SIZE) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.block_size = block_size
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_q4_0_weight(self.weight, block_size=self.block_size)
        return F.linear(x, w_q, self.bias)

    def to_plain_linear(self) -> nn.Linear:
        plain = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        plain.weight = self.weight
        plain.bias = self.bias
        return plain


def replace_linears_with_q4_0(
    model: nn.Module,
    target_names: tuple[str, ...] = DEFAULT_Q4_0_PROJECTION_NAMES,
) -> list[str]:
    """Replace transformer projection nn.Linear layers with Q40Linear wrappers."""

    replaced: list[str] = []
    for parent_name, parent_module in list(model.named_modules()):
        for child_name, child in list(parent_module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                if child.in_features % Q4_0_BLOCK_SIZE != 0:
                    continue
                setattr(parent_module, child_name, Q40Linear(child))
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                replaced.append(full_name)
    return replaced


def unwrap_q4_0_linears(model: nn.Module) -> int:
    """Restore Q40Linear modules back to plain nn.Linear before HF safetensors save."""

    count = 0
    for _, parent_module in list(model.named_modules()):
        for child_name, child in list(parent_module.named_children()):
            if isinstance(child, Q40Linear):
                setattr(parent_module, child_name, child.to_plain_linear())
                count += 1
    return count


def inspect_gguf_tensor_types(q4_0_gguf_path: Path) -> dict[str, str]:
    """Return mapping of tensor name -> ggml quantization type name."""

    from gguf import GGUFReader

    reader = GGUFReader(str(q4_0_gguf_path))
    return {tensor.name: tensor.tensor_type.name for tensor in reader.tensors}


def verify_q4_0_exporter_alignment(
    f16_gguf_path: Path,
    q4_0_gguf_path: Path,
    output_json: Path | None = None,
    *,
    sample_tensors: tuple[str, ...] = (
        "blk.0.attn_q.weight",
        "blk.0.ffn_down.weight",
        "blk.23.attn_o.weight",
        "blk.23.ffn_up.weight",
    ),
) -> dict[str, Any]:
    """Compare our fake_quant_q4_0 output on F16 GGUF tensors vs llama-quantize Q4_0 output."""

    import numpy as np
    from gguf import GGUFReader, dequantize

    f16_reader = GGUFReader(str(f16_gguf_path))
    q4_reader = GGUFReader(str(q4_0_gguf_path))
    f16_map = {t.name: t for t in f16_reader.tensors}
    q4_map = {t.name: t for t in q4_reader.tensors}

    type_counts: dict[str, int] = {}
    q4_0_names: list[str] = []
    for tensor in q4_reader.tensors:
        tname = tensor.tensor_type.name
        type_counts[tname] = type_counts.get(tname, 0) + 1
        if tname == "Q4_0":
            q4_0_names.append(tensor.name)

    results: list[dict[str, Any]] = []
    for name in sample_tensors:
        if name not in f16_map or name not in q4_map:
            continue
        f16_t = f16_map[name]
        q4_t = q4_map[name]
        if q4_t.tensor_type.name != "Q4_0":
            results.append({"name": name, "tensor_type": q4_t.tensor_type.name, "skipped": True})
            continue
        arr_f16 = np.array(f16_t.data, dtype=np.float32)
        arr_q4 = np.array(dequantize(q4_t.data, q4_t.tensor_type), dtype=np.float32)
        fake_q = quantize_dequantize_q4_0(torch.from_numpy(arr_f16)).numpy()
        diff = np.abs(fake_q - arr_q4)
        exact_rate = float((diff <= 1e-6).mean())
        close_rate = float((diff <= 1e-4).mean())
        results.append(
            {
                "name": name,
                "tensor_type": q4_t.tensor_type.name,
                "shape": list(arr_f16.shape),
                "elements": int(arr_f16.size),
                "exact_match_rate_1e6": exact_rate,
                "close_match_rate_1e4": close_rate,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
            }
        )

    all_passed = bool(results) and all(
        r.get("skipped") or (r["exact_match_rate_1e6"] >= 0.99 and r["max_abs_diff"] < 1e-2)
        for r in results
    )
    report = {
        "schema_version": 1,
        "f16_gguf": str(f16_gguf_path),
        "q4_0_gguf": str(q4_0_gguf_path),
        "q4_0_tensor_type_counts": dict(sorted(type_counts.items())),
        "q4_0_tensor_count": len(q4_0_names),
        "q4_0_sample_names": q4_0_names[:10],
        "non_q4_0_tensors": [
            {"name": t.name, "type": t.tensor_type.name}
            for t in q4_reader.tensors
            if t.tensor_type.name != "Q4_0" and not t.name.endswith("_norm.weight")
        ],
        "checked_tensors": results,
        "all_passed": all_passed,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f16-gguf", type=Path, required=True)
    parser.add_argument("--q4-0-gguf", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    report = verify_q4_0_exporter_alignment(args.f16_gguf, args.q4_0_gguf, args.output_json)
    print("Q4_0_ALIGNMENT_REPORT " + json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
