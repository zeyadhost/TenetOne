import json
import struct

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("scanrec", Path(__file__).parents[1] / "tools" / "scanrec.py")
scanrec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanrec)
scan = scanrec.scan


def vi(x):
    out = bytearray()
    while True:
        if not x & ~0x7F:
            out.append(x)
            return bytes(out)
        out.append((x & 0x7F) | 0x80)
        x >>= 7


def ev(t, side, pid, payload):
    return {"t": t, "d": side, "id": pid, "p": payload.hex()}


def test_scanrec_summarizes_positions_clicks_and_hurt(tmp_path):
    rows = [{"v": 1, "name": "Human", "source": "client-java-agent"}]
    rows.append(ev(0.0, "s", 0x01, struct.pack(">i", 1) + b"\x00\x00"))
    rows.append(ev(0.1, "s", 0x0C, vi(2) + bytes(16) + struct.pack(">iii", 0, 128, 64) + bytes(8)))
    rows.append(ev(0.1, "s", 0x38, vi(0) + vi(1) + bytes(16) + vi(8) + b"Opponent" + vi(0) + vi(0) + b"\x00"))
    rows.append(ev(0.2, "c", 0x04, struct.pack(">ddd?", 0.0, 4.0, 0.0, True)))
    rows.append(ev(0.5, "c", 0x0A, b""))
    rows.append(ev(0.6, "c", 0x0A, b""))
    rows.append(ev(0.7, "s", 0x1A, struct.pack(">ib", 2, 2)))
    path = tmp_path / "rec.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    out = scan(path)
    assert out["parse_errors"] == 0
    assert out["opponent_entity"] == 2
    assert out["opponent_name"] == "Opponent"
    assert out["swings"] == 2 and out["close_swings"] == 2
    assert out["opponent_hurt_events"] == 1
    assert out["click_abs_yaw_error_median"] < 1.0


def test_post_hit_distance_curve_interpolates_both_positions():
    own = [(0.0, 0.0, 4.0, 0.0), (1.0, 0.0, 4.0, 0.0)]
    opp = [(0.0, 3.0, 4.0, 0.0), (1.0, 4.0, 4.0, 0.0)]
    curve = scanrec.post_hit_distance_curve(own, opp, [0.5], first=10, last=10)
    assert curve[0]["median"] == 4.0
