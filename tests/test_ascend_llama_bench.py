from __future__ import annotations

import json
from pathlib import Path

import pytest

from deploy_ascend310b.benchmark_llama_cpu import (
    LlamaCpuBenchError,
    parse_npu_smi,
    parse_proc_stat,
    parse_proc_status,
    parse_sse_completion_stream,
)
from deploy_ascend310b.prepare_llama_stress_prompts import (
    StressPromptError,
    build_stress_prompt_bundle,
    render_qwen25_chatml,
    validate_stress_path,
)

ROOT = Path(__file__).parents[1]
STRESS_PATH = ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "stress.jsonl"
TRAIN_PATH = ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


def test_render_qwen25_chatml() -> None:
    rendered = render_qwen25_chatml(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert rendered == (
        "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    )


def test_validate_stress_path_rejects_locked() -> None:
    with pytest.raises(StressPromptError):
        validate_stress_path(Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"))
    with pytest.raises(StressPromptError):
        validate_stress_path(Path("some/dir/test.jsonl"))


@pytest.mark.skipif(
    not (STRESS_PATH.is_file() and TRAIN_PATH.is_file()),
    reason="local v1 dataset is Git-ignored",
)
def test_build_stress_prompt_bundle_isolation() -> None:
    bundle = build_stress_prompt_bundle(stress_path=STRESS_PATH, train_path=TRAIN_PATH)
    assert len(bundle["zero_shot_base"]) == 100
    assert len(bundle["few_shot5_base"]) == 100
    assert len(bundle["schema_switch_probes"]) == 5
    probe_schemas = [p["schema_id"] for p in bundle["schema_switch_probes"]]
    assert probe_schemas == ["base", "base", "dev_ood", "dev_ood", "base"]
    for item in bundle["zero_shot_base"] + bundle["few_shot5_base"]:
        assert item["split"] == "stress"
        assert item["schema_id"] == "base"
        assert item["prompt"].endswith("<|im_start|>assistant\n")
    for p in bundle["schema_switch_probes"]:
        assert "inform_metro" not in p["prompt"]
        assert "locked_test_ood" not in p["prompt"]


def test_parse_proc_status_and_stat() -> None:
    status_text = (
        "Name:\tllama-server\nVmHWM:\t  412672 kB\nVmRSS:\t  399360 kB\nVmSwap:\t       0 kB\n"
    )
    status = parse_proc_status(status_text)
    assert status["vm_hwm_mb"] == pytest.approx(403.0)
    assert status["vm_rss_mb"] == pytest.approx(390.0)
    assert status["vm_swap_mb"] == 0.0

    # comm includes spaces and nested parentheses to verify rfind(')') parsing.
    stat_text = (
        "1234 (llama server (cpu)) S 1 1234 1234 0 -1 4194304 500 0 12 0 345 67 0 0 20 0 4 0"
    )
    stat = parse_proc_stat(stat_text)
    assert stat == {"minflt": 500, "majflt": 12, "utime_ticks": 345, "stime_ticks": 67}

    with pytest.raises(LlamaCpuBenchError):
        parse_proc_stat("broken stat line")


def test_parse_npu_smi() -> None:
    sample = "\n".join(
        [
            "| npu-smi 23.0.rc3  Version: 23.0.rc3 |",
            "| 0       310B4     | OK   | 6.6  37  15 / 15 |",
            "| 0       0         | NA   | 0    1444 / 3513 |",
        ]
    )
    parsed = parse_npu_smi(sample)
    assert parsed["npu_health"] == "OK"
    assert parsed["power_w"] == 6.6
    assert parsed["temperature_c"] == 37.0
    assert parsed["aicore_percent"] == 0.0
    assert parsed["npu_memory_used_mb"] == 1444
    assert parsed["npu_memory_total_mb"] == 3513


def test_parse_sse_completion_stream() -> None:
    ticks = iter([10.5, 11.2])
    chunks = [
        b'data: {"content": "", "stop": false}\n',
        b'data: {"content": "{\\"intent\\":", "stop": false}\n',
        (
            b"data: "
            + json.dumps(
                {
                    "content": ' "reject", "slots": {}}',
                    "stop": True,
                    "stop_type": "eos",
                    "stopped_eos": True,
                    "tokens_cached": 420,
                    "timings": {
                        "cache_n": 380,
                        "prompt_n": 25,
                        "prompt_ms": 480.0,
                        "predicted_n": 10,
                        "predicted_ms": 1000.0,
                    },
                }
            ).encode("utf-8")
            + b"\n"
        ),
    ]
    res = parse_sse_completion_stream(chunks, started_s=10.0, clock=lambda: next(ticks))
    assert res["content"] == '{"intent": "reject", "slots": {}}'
    assert res["client_ttft_ms"] == pytest.approx(500.0)
    assert res["client_e2e_ms"] == pytest.approx(1200.0)
    assert res["cache_n"] == 380
    assert res["prompt_n"] == 25
    assert res["predicted_n"] == 10
    assert res["decode_tok_s"] == pytest.approx(10.0)
    assert res["tokens_cached"] == 420
    assert res["stopped_eos"] is True
