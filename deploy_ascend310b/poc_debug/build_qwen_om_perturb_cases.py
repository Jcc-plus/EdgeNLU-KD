"""Build single-token perturbation cases: modified inputs + fresh ORT references."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(r"E:\document\文件\简历\EdgeNLU-KD")
BASE = ROOT / "artifacts/step5/qwen_om_poc"
OUT_DIR = BASE / "perturbation"
CASES_DIR = OUT_DIR / "cases"
KEY_INPUTS = ["input_ids", "cos", "sin", "attention_mask", "past_k", "past_v", "last_idx"]
REPL = 7568

# case_id, group, observe_token, modify_pos, modify_token, description
SPECS = [
    ("A_baseline", "baseline", 8, None, None, "原始输入，基准"),
    ("B_tok9_eq_4906", "main", 8, 9, 4906, "input_ids[0,9] 改为与 input_ids[0,8] 相同(4906)"),
    ("C_tok9_7568", "main", 8, 9, 7568, "input_ids[0,9] 改为 7568"),
    ("D_tok10_7568_negctrl", "main", 8, 10, 7568, "恢复原始输入，仅修改 input_ids[0,10]=7568（负对照）"),
    ("E_tok26_7568_obs25", "block", 25, 26, 7568, "块验证：修改下一行 token26=7568，观察 token25"),
    ("F_tok43_7568_obs42", "block", 42, 43, 7568, "块验证：修改下一行 token43=7568，观察 token42"),
    ("G_tok58_7568_obs57", "block", 57, 58, 7568, "块验证：修改下一行 token58=7568，观察 token57"),
    ("H_tok1_7568_obs0", "control", 0, 1, 7568, "正常区域对照：修改 token1=7568，观察 token0"),
    ("I_tok4_7568_obs3", "control", 3, 4, 7568, "正常区域对照：修改 token4=7568，观察 token3"),
    ("J_tok18_7568_obs17", "control", 17, 18, 7568, "正常区域对照：修改 token18=7568，观察 token17"),
    ("K_tok17_7568_obs16", "boundary", 16, 17, 7568, "边界 16：修改 token17=7568（token16 本身也是 7568）"),
    ("L_tok34_7568_obs33", "boundary", 33, 34, 7568, "边界 33：修改 token34=7568"),
    ("M_tok51_7568_obs50", "boundary", 50, 51, 7568, "边界 50：修改 token51=7568"),
]


def main() -> None:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    ref = np.load(BASE / "ref_s64.npz")
    orig_ids = ref["input_ids"].copy()
    base_feed = {k: ref[k].copy() for k in KEY_INPUTS}
    sess = ort.InferenceSession(
        str(BASE / "qwen25_05b_l2_static_s64.onnx"), providers=["CPUExecutionProvider"]
    )
    sess_inputs = [i.name for i in sess.get_inputs()]
    assert set(sess_inputs) == set(KEY_INPUTS), sess_inputs

    # sanity: original ORT run reproduces saved refs bit-exactly
    base_outs = sess.run(["logits", "new_k", "new_v"], base_feed)
    for name, out in zip(["logits", "new_k", "new_v"], base_outs):
        assert np.array_equal(out, ref[f"ref_{name}"]), f"ORT replay mismatch on {name}"
    base_new_v = base_outs[2]
    base_new_k = base_outs[1]

    manifest_cases = []
    ort_checks = {}
    for case_id, group, obs, pos, new_tok, desc in SPECS:
        feed = {k: v.copy() for k, v in base_feed.items()}
        changed = []
        if pos is not None:
            old = int(feed["input_ids"][0, pos])
            feed["input_ids"][0, pos] = np.int32(new_tok)
            changed = [{"pos": pos, "old_token_id": old, "new_token_id": int(new_tok)}]
        outs = sess.run(["logits", "new_k", "new_v"], feed)
        logits, new_k, new_v = outs
        assert logits.dtype == np.float16 and new_k.dtype == np.float16 and new_v.dtype == np.float16

        # ORT row-invariance check at observed token (layer0 new_v/new_k row)
        obs_v_diff = float(np.abs(new_v[0, :, obs, :].astype(np.float32) - base_new_v[0, :, obs, :].astype(np.float32)).max())
        obs_k_diff = float(np.abs(new_k[0, :, obs, :].astype(np.float32) - base_new_k[0, :, obs, :].astype(np.float32)).max())
        logits_diff = float(np.abs(logits.astype(np.float32) - base_outs[0].astype(np.float32)).max())
        row_v_bit_equal = bool(np.array_equal(new_v[0, :, obs, :], base_new_v[0, :, obs, :]))

        np.savez(
            CASES_DIR / f"{case_id}.npz",
            **feed,
            ref_logits=logits,
            ref_new_k=new_k,
            ref_new_v=new_v,
        )
        tokens_row = feed["input_ids"][0].tolist()
        manifest_cases.append(
            {
                "case_id": case_id,
                "group": group,
                "description": desc,
                "observe_token": int(obs),
                "observe_token_id_before": int(orig_ids[0, obs]),
                "observe_token_id_after": int(feed["input_ids"][0, obs]),
                "token_ids_changed": changed,
                "tokens_around_observe_before": [int(x) for x in orig_ids[0, max(0, obs - 1): obs + 2]],
                "tokens_around_observe_after": [int(x) for x in tokens_row[max(0, obs - 1): obs + 2]],
                "case_npz": str((CASES_DIR / f"{case_id}.npz")),
            }
        )
        ort_checks[case_id] = {
            "ort_layer0_new_v_observe_row_maxdiff_vs_A": obs_v_diff,
            "ort_layer0_new_k_observe_row_maxdiff_vs_A": obs_k_diff,
            "ort_layer0_new_v_observe_row_bit_equal_A": row_v_bit_equal,
            "ort_logits_maxdiff_vs_A": logits_diff,
        }
        print(f"{case_id}: obs={obs} changed={changed} ORT obs_row Vdiff={obs_v_diff:.6g} Kdiff={obs_k_diff:.6g} logitsdiff={logits_diff:.6g}")

    manifest = {
        "schema_version": 1,
        "source_ref_npz": str(BASE / "ref_s64.npz"),
        "onnx": str(BASE / "qwen25_05b_l2_static_s64.onnx"),
        "ort_version": ort.__version__,
        "replacement_token_id_for_block_control": REPL,
        "ort_replay_bit_exact_vs_saved_ref": True,
        "cases": manifest_cases,
        "ort_checks": ort_checks,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(
        OUT_DIR / "A_baseline_ort_and_inputs.npz",
        **base_feed,
        ref_logits=base_outs[0],
        ref_new_k=base_outs[1],
        ref_new_v=base_outs[2],
    )
    print("wrote", OUT_DIR / "manifest.json", "cases:", len(manifest_cases))


if __name__ == "__main__":
    main()