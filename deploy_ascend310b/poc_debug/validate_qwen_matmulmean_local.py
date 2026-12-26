#!/usr/bin/env python3
"""Local ONNX Runtime validation of the Step-6 MatMul-mean candidate.

Runs the pristine and candidate static-S64 ONNX side by side on CPU, saves
both reference output sets, checks the A/B/C/D and full 13-case perturbation
inputs, and reports numeric parity metrics.  Does not touch board artifacts.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
except ModuleNotFoundError:
    fallback = Path(
        r"C:\Users\123\AppData\Local\uv\cache\archive-v0\mXU1Pq4hrE8T2U7m\Lib\site-packages"
    )
    if fallback.exists():
        sys.path.insert(0, str(fallback))
    import numpy as np
    import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "step5" / "qwen_om_poc"
ORIGINAL_ONNX = BASE / "qwen25_05b_l2_static_s64.onnx"
CANDIDATE_ONNX = BASE / "matmulmean_fix" / "qwen25_05b_l2_static_s64_matmulmean.onnx"
REF_NPZ = BASE / "ref_s64.npz"
PERT_DIR = BASE / "perturbation"
CASES_DIR = PERT_DIR / "cases"
OUT_DIR = BASE / "matmulmean_fix" / "local_validation"
INPUT_NAMES = ["input_ids", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx"]
OUTPUT_NAMES = ["logits", "new_k", "new_v"]
KEY_ROWS = [7, 8, 9, 15, 16, 17, 25, 33, 42, 50, 57, 63]


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    d = x - y
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "cosine": float(np.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 else 1.0,
        "exact_equal": bool(np.array_equal(np.asarray(a), np.asarray(b))),
    }


def compare_outputs(actual: dict[str, np.ndarray], ref: dict[str, np.ndarray], is_logits: bool = True) -> dict:
    out = {}
    for name in OUTPUT_NAMES:
        m = metrics(actual[name], ref[name])
        if name == "logits":
            ra = int(np.argmax(actual[name].astype(np.float32).reshape(-1)))
            rr = int(np.argmax(ref[name].astype(np.float32).reshape(-1)))
            m.update({"actual_argmax": ra, "ref_argmax": rr, "argmax_match": ra == rr})
        out[name] = m
    return out


def run_case(sess: ort.InferenceSession, data: np.lib.npyio.NpzFile | dict) -> dict[str, np.ndarray]:
    feed = {name: np.ascontiguousarray(data[name]) for name in INPUT_NAMES}
    outs = sess.run(OUTPUT_NAMES, feed)
    return {name: arr for name, arr in zip(OUTPUT_NAMES, outs)}


def save_outputs(path: Path, outs: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"ref_{k}": v for k, v in outs.items()})


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    t0 = time.time()
    orig_sess = ort.InferenceSession(str(ORIGINAL_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    cand_sess = ort.InferenceSession(str(CANDIDATE_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    load_seconds = time.time() - t0
    for label, sess in (("original", orig_sess), ("candidate", cand_sess)):
        names = [i.name for i in sess.get_inputs()]
        if names != INPUT_NAMES:
            raise RuntimeError(f"{label} input names {names} != {INPUT_NAMES}")

    ref = np.load(REF_NPZ)
    ref_saved = {name: ref[f"ref_{name}"] for name in OUTPUT_NAMES}
    t0 = time.time()
    orig_base = run_case(orig_sess, ref)
    orig_base_seconds = time.time() - t0
    t0 = time.time()
    cand_base = run_case(cand_sess, ref)
    cand_base_seconds = time.time() - t0
    save_outputs(OUT_DIR / "ort_original_s64.npz", orig_base)
    save_outputs(OUT_DIR / "ort_matmulmean_s64.npz", cand_base)

    report: dict = {
        "schema_version": 1,
        "original_onnx": str(ORIGINAL_ONNX),
        "candidate_onnx": str(CANDIDATE_ONNX),
        "ort_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "load_seconds": round(load_seconds, 3),
        "original_run_seconds": round(orig_base_seconds, 3),
        "candidate_run_seconds": round(cand_base_seconds, 3),
        "original_vs_saved_ref": compare_outputs(orig_base, ref_saved),
        "candidate_vs_saved_ref": compare_outputs(cand_base, ref_saved),
        "candidate_vs_original": compare_outputs(cand_base, orig_base),
        "base_outputs": {
            "logits": {
                "original_argmax": int(np.argmax(orig_base["logits"].astype(np.float32))),
                "candidate_argmax": int(np.argmax(cand_base["logits"].astype(np.float32))),
                "saved_ref_argmax": int(np.argmax(ref_saved["logits"].astype(np.float32))),
            }
        },
        "perturbation": {},
    }

    manifest = json.loads((PERT_DIR / "manifest.json").read_text(encoding="utf-8"))
    obs_map = {c["case_id"]: int(c["observe_token"]) for c in manifest["cases"]}
    base_a_orig = None
    base_a_cand = None
    for case_id, obs in obs_map.items():
        case_path = CASES_DIR / f"{case_id}.npz"
        case = np.load(case_path)
        saved_case_ref = {name: case[f"ref_{name}"] for name in OUTPUT_NAMES}
        t0 = time.time()
        o_orig = run_case(orig_sess, case)
        t_orig = time.time() - t0
        t0 = time.time()
        o_cand = run_case(cand_sess, case)
        t_cand = time.time() - t0
        save_outputs(OUT_DIR / "perturbation_ort" / "original" / f"{case_id}.npz", o_orig)
        save_outputs(OUT_DIR / "perturbation_ort" / "matmulmean" / f"{case_id}.npz", o_cand)
        if case_id == "A_baseline":
            base_a_orig = o_orig
            base_a_cand = o_cand
        entry = {
            "observe_token": obs,
            "timing_seconds": {"original": round(t_orig, 3), "candidate": round(t_cand, 3)},
            "original_replay_vs_case_saved_ref": compare_outputs(o_orig, saved_case_ref),
            "candidate_vs_case_saved_ref": compare_outputs(o_cand, saved_case_ref),
            "candidate_vs_original": compare_outputs(o_cand, o_orig),
        }
        if base_a_orig is not None and case_id != "A_baseline":
            ov_orig = float(np.abs(o_orig["new_v"][0, :, obs, :].astype(np.float32) - base_a_orig["new_v"][0, :, obs, :].astype(np.float32)).max())
            ov_cand = float(np.abs(o_cand["new_v"][0, :, obs, :].astype(np.float32) - base_a_cand["new_v"][0, :, obs, :].astype(np.float32)).max())
            ok_orig = float(np.abs(o_orig["new_k"][0, :, obs, :].astype(np.float32) - base_a_orig["new_k"][0, :, obs, :].astype(np.float32)).max())
            ok_cand = float(np.abs(o_cand["new_k"][0, :, obs, :].astype(np.float32) - base_a_cand["new_k"][0, :, obs, :].astype(np.float32)).max())
            entry["observe_row_vs_A"] = {
                "original_layer0_new_v_max_abs_diff": ov_orig,
                "candidate_layer0_new_v_max_abs_diff": ov_cand,
                "original_layer0_new_k_max_abs_diff": ok_orig,
                "candidate_layer0_new_k_max_abs_diff": ok_cand,
                "original_v_bit_equal": bool(np.array_equal(o_orig["new_v"][0, :, obs, :], base_a_orig["new_v"][0, :, obs, :])),
                "candidate_v_bit_equal": bool(np.array_equal(o_cand["new_v"][0, :, obs, :], base_a_cand["new_v"][0, :, obs, :])),
            }
        report["perturbation"][case_id] = entry
        print(
            f"CASE {case_id}: orig_replay_exact={all(entry['original_replay_vs_case_saved_ref'][n]['exact_equal'] for n in OUTPUT_NAMES)} "
            f"cand_vs_orig_logits_max={entry['candidate_vs_original']['logits']['max_abs']:.7g} "
            f"argmax_match={entry['candidate_vs_original']['logits']['argmax_match']} "
            f"orig_t={t_orig:.2f}s cand_t={t_cand:.2f}s",
            flush=True,
        )

    (OUT_DIR / "local_validation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("BASE candidate_vs_original:", json.dumps(report["candidate_vs_original"], ensure_ascii=False))
    print("BASE original_vs_saved_ref:", json.dumps(report["original_vs_saved_ref"], ensure_ascii=False))
    print("wrote", OUT_DIR / "local_validation_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())