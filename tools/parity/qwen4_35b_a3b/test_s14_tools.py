"""Host regressions for Qwen4 scorer startup, server bind order and AMD trace consumption."""

import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from tools.parity.qwen4_35b_a3b.speculation_diagnostics import sessions, summarize


def executable(name):
    root = Path(os.environ.get("NINFER_TEST_APP_DIR", "build-r9700/apps"))
    binary = root / name
    if not binary.is_file():
        pytest.skip(f"build {name} to exercise the executable")
    return binary


def test_encode_qwen4_whole_word(tmp_path):
    artifact = os.environ.get("NINFER_TEST_QWEN4_ARTIFACT")
    if not artifact:
        pytest.skip("set NINFER_TEST_QWEN4_ARTIFACT to the named preview artifact")
    text = tmp_path / "input.txt"
    # This is one whole-word merge exception in Qwen4; Qwen3-mode BPE emits 50341 330 22178.
    text.write_text("anjutnya\n", encoding="utf-8")
    ids = tmp_path / "out.ids"
    command = [
        executable("ninfer-ppl"),
        "--encode",
        "--weights",
        artifact,
        "--text",
        text,
        "--ids",
        ids,
    ]
    subprocess.run(command, check=True, timeout=30)
    assert ids.read_bytes() == b"155791 198\n"
    bad = subprocess.run([*command, "--skip", "half"], capture_output=True, check=False, timeout=30)
    assert bad.returncode == 1 and b"--skip does not apply to --encode" in bad.stderr


def test_serve_binds_before_opening_artifact(tmp_path):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        artifact = tmp_path / "absent.ninfer"
        # Even the request-log path alias check belongs after bind, under the watchdog.
        result = subprocess.run(
            [
                executable("ninfer-serve"),
                artifact,
                "--port",
                str(port),
                "--request-log-jsonl",
                artifact,
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    assert result.returncode == 1 and f"failed to bind 127.0.0.1:{port}" in result.stderr
    assert "absent.ninfer" not in result.stderr and not artifact.exists()


def trace_session(sid, *, dropped=0):
    records = [
        {
            "event": "session_start",
            "version": 1,
            "target": "qwen4_35b_a3b",
            "ceiling": 3,
            "adaptive": False,
        },
        {
            "event": "timing",
            "batch": 1,
            "concurrency": 1,
            "k": 3,
            "verify_ms": 2,
            "host_decode_ms": 3,
            "host_commit_ms": 0.5,
            "copy_overlap": False,
        },
        {
            "event": "row",
            "request": 1,
            "batch": 1,
            "extent": 2,
            "accepted": 1,
            "raw_accepted": 2,
            "published": 1,
            "sampler": "p-less",
            "top1_q": [0.4, 0.6, 0.2],
            "prior_hazard_exposure": [0] * 7,
            "full_walk": False,
        },
        {"event": "request_outcome", "request": 1, "finish": "output_limit", "generated": 2},
        {"event": "drops", "batches": dropped, "outcomes": 0},
        {"event": "session_end"},
    ]
    return "".join(json.dumps({**event, "session": sid}) + "\n" for event in records)


def test_appended_speculation_sessions(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(trace_session("first") + trace_session("second"))
    data = sessions(trace)
    assert list(data) == ["first", "second"]
    for session in data.values():
        (cell,) = summarize(session, {1})["cells"]
        assert cell["published"] == 1 and cell["mean_verify_ms"] == 2
        assert cell["samplers"]["p-less"]["acceptance"] == 0.5
    trace.write_text(trace_session("first", dropped=1))
    with pytest.raises(ValueError, match="dropped telemetry"):
        sessions(trace)
