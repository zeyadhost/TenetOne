"""Key recovery from a recording, checked against the inputs the recorded client really used.

The fixture is a real session from scripts/play.py: a LiveAgent stood in for the human and
logged its hand outputs each tick (standin_truth), while the relay recorded its packets.
"""
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from mcpvp.il.replay import Replay, decode, summarize

DATA = Path(__file__).parent / "data"
# The stand-in logs one input row for the tick it spawned on, before the recording has a
# movement packet to pair with it.
TRUTH_LEAD = 1


def _decoded(tmp_path):
    rec = tmp_path / "rec.jsonl"
    with gzip.open(DATA / "standin_rec.jsonl.gz", "rb") as src, open(rec, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return decode(rec)


def test_keys_recovered(tmp_path):
    d = _decoded(tmp_path)
    with gzip.open(DATA / "standin_truth.jsonl.gz", "rt") as f:
        truth = np.array([json.loads(line)[:7] for line in f])
    act, known = d["act"][TRUTH_LEAD:], d["known"][TRUTH_LEAD:]
    n = min(len(act), len(truth))
    act, known, truth = act[:n], known[:n], truth[:n]
    label = np.stack([act[:, 0] - 1, act[:, 1] - 1, act[:, 2], act[:, 3], act[:, 4], act[:, 5], act[:, 6]], 1)
    agree = lambda i: (label[known[:, i], i] == truth[known[:, i], i]).mean()
    assert agree(0) > 0.98 and agree(1) > 0.98          # forward/back, strafe
    assert agree(2) > 0.98 and agree(3) > 0.98          # jump, sprint where they mattered
    assert agree(4) == 1.0 and agree(6) == 1.0          # sneak, sword block
    assert known[:, 0].mean() > 0.95
    # Clicks during the attack cooldown send no packet, so some are invisible to the recording.
    assert agree(5) > 0.85
    assert d["valid"].mean() > 0.9


def test_summary(tmp_path):
    s = summarize(_decoded(tmp_path))
    assert s["ticks"] > 1000 and 0 < s["clicks_per_s"] < 20 and s["reproduced"] > 0.9


def test_boxing_recording_uses_open_rules():
    head = dict(v=1, name="Human", arena=[0.0, 4.0, 0.0], half=8, mode="boxing")
    rp = Replay(head)
    assert rp.rules.open and not rp.rules.damage_enabled


def test_agent_recording_uses_generic_open_rules_without_arena():
    head = dict(v=1, name="Human", source="client-java-agent")
    rp = Replay(head)
    assert rp.rules.open and rp.rules.damage_enabled and rp.rules.max_ticks >= 10**8
