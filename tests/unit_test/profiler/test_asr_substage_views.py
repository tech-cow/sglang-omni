# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR request-build sub-stage intervals surface in stage_breakdown (#831).

The request builder emits asr_decode / asr_feature / asr_assemble start-end
spans so the scheduler_request_build cost can be attributed. This checks those
pairs are registered in the stage-breakdown view and aggregate correctly.
Framework-free (views.py is stdlib-only) -- runs on CPU with no model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sglang_omni.profiler.views import stage_breakdown


def _write_events(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for ev in events:
            fp.write(json.dumps(ev))
            fp.write("\n")


def _ev(request_id, stage, name, ts, **md):
    return {
        "request_id": request_id,
        "stage": stage,
        "event_name": name,
        "timestamp_ns": ts,
        "run_id": "run_test",
        "pid": os.getpid(),
        "metadata": md,
    }


def test_asr_substages_in_stage_breakdown(tmp_path: Path) -> None:
    # One ASR build: decode 10 ms (= load 7 ms + resample 3 ms), feature 2 ms,
    # assemble 1 ms.
    events = [
        _ev("r1", "asr", "asr_decode_start", 0),
        _ev("r1", "asr", "asr_decode_load_start", 0),
        _ev("r1", "asr", "asr_decode_load_end", 7_000_000),
        _ev("r1", "asr", "asr_decode_resample_start", 7_000_000),
        _ev("r1", "asr", "asr_decode_resample_end", 10_000_000),
        _ev("r1", "asr", "asr_decode_end", 10_000_000),
        _ev("r1", "asr", "asr_feature_start", 10_000_000),
        _ev("r1", "asr", "asr_feature_end", 12_000_000),
        _ev("r1", "asr", "asr_assemble_start", 12_000_000),
        _ev("r1", "asr", "asr_assemble_end", 13_000_000),
    ]
    _write_events(tmp_path / "events_asr_1.jsonl", events)

    rows = stage_breakdown(source=tmp_path)
    by_key = {(r.stage, r.interval_name): r for r in rows}

    assert ("asr", "asr_decode_start->asr_decode_end") in by_key
    assert by_key[("asr", "asr_decode_start->asr_decode_end")].total_ms == 10.0
    # decode split: load + resample sum back to the full decode interval.
    assert by_key[("asr", "asr_decode_load_start->asr_decode_load_end")].total_ms == 7.0
    assert (
        by_key[("asr", "asr_decode_resample_start->asr_decode_resample_end")].total_ms
        == 3.0
    )
    assert by_key[("asr", "asr_feature_start->asr_feature_end")].total_ms == 2.0
    assert by_key[("asr", "asr_assemble_start->asr_assemble_end")].total_ms == 1.0


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        test_asr_substages_in_stage_breakdown(Path(d))
    print("OK: asr sub-stage intervals aggregate correctly")
