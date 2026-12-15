"""Run the bridging policy on a real 1.8 server: build a course, let it cross, repeat, report."""
import argparse
import json
import os
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_duel as ld  # noqa: E402

from mcpvp.rl.bridge import AXES, PLATFORM_HALF  # noqa: E402

ORIGIN = (0, 100, 0)     # world block the simulator's (0, 0, 0) sits at: high over the flat world, so a fall is a fall
SPAN = 19                # blocks cleared either side of the start before each run
RUN_SECONDS = 75
EFFECTS = ("minecraft:resistance 1000000 4 true", "minecraft:saturation 1000000 255 true")
BLOCKS = 32


def build(srv, axis, sign, gap):
    ox, oy, oz = ORIGIN
    y = oy - 1
    ld.fill(srv, f"{ox - SPAN} {y - 2} {oz - SPAN} {ox + SPAN} {y + 4} {oz + SPAN}", "minecraft:air")
    h = PLATFORM_HALF
    far = [0, 0]
    far[axis // 2] = sign * (gap + 2 * h + 1)
    for cx, cz in ((0, 0), far):
        ld.fill(srv, f"{ox + cx - h} {y} {oz + cz - h} {ox + cx + h} {y} {oz + cz + h}", "minecraft:stone")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--jar", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--gaps", type=int, nargs="+", default=[4, 6, 8, 10])
    ap.add_argument("--console", action="append", default=[])
    ap.add_argument("--log")
    a = ap.parse_args()
    from mcpvp.live.bridge import LiveBridge

    srv = ld.Server(a.jar, a.workdir)
    if not srv.wait_for(r"Done \(")[0]:
        raise RuntimeError("server did not start")
    name, rng = "Bridger", np.random.default_rng(0)
    trace = open(os.path.join(tempfile.gettempdir(), f"mcpvp-{name}.log"), "w")
    ag = LiveBridge("127.0.0.1", ld.PORT, name, a.checkpoint, origin=ORIGIN,
                    log=lambda *x: print(*x, file=trace, flush=True))
    if os.environ.get(ld.TRACE_ENV):
        def tick_trace(inp):
            s = ag.sim
            print("tick", ag.stats["ticks"], "run", ag.run_ticks, "fwd", int(inp[0][0, 0]), "strafe", int(inp[1][0, 0]),
                  "jump", int(inp[2][0, 0]), "sprint", int(inp[3][0, 0]), "sneak", int(inp[4][0, 0]),
                  "use", int(inp[6][0, 0]), "turn", round(float(inp[7][0, 0]), 2), round(float(inp[8][0, 0]), 2),
                  "held", int(s.held[0, 0]), "pos", np.round(s.pos[0, 0], 4).tolist(), "mot", np.round(s.mot[0, 0], 4).tolist(),
                  "yaw", round(float(s.yaw[0, 0]), 2), "pitch", round(float(s.pitch[0, 0]), 2),
                  "gnd", int(s.on_ground[0, 0]), "t", round(time.time() % 3600, 2), file=trace, flush=True)
        ag.on_inputs = tick_trace
        raw_send = ag.conn.send

        def send(pid, payload=b""):
            if pid not in (0x00, 0x03, 0x04, 0x05, 0x06, 0x0F):
                print("send", hex(pid), payload.hex()[:40], "t", round(time.time() % 3600, 2), file=trace, flush=True)
            raw_send(pid, payload)
        ag.conn.send = send
    stop = threading.Event()
    th = threading.Thread(target=lambda: ag.run(stop=stop.is_set), daemon=True)
    th.start()
    srv.wait_for(rf"{name}.*logged in")
    for c in a.console:
        srv.cmd(c)
    srv.cmd(f"gamemode 0 {name}")
    for e in EFFECTS:
        srv.cmd(f"effect {name} {e}")
    ox, oy, oz = ORIGIN
    out = []
    try:
        for i in range(a.runs):
            axis, sign = AXES[rng.integers(len(AXES))]
            gap = int(a.gaps[i % len(a.gaps)])
            srv.cmd(f"tp {name} {ox + 0.5} {oy + 60} {oz + 0.5}")   # out of the way while the course is rebuilt
            t = ag.stats["teleports"]
            while ag.stats["teleports"] == t and th.is_alive():
                time.sleep(0.02)
            ag.course(int(axis), int(sign), gap)
            build(srv, int(axis), int(sign), gap)
            srv.cmd(f"clear {name}")
            srv.cmd(f"replaceitem entity {name} slot.hotbar.0 diamond_sword")
            srv.cmd(f"replaceitem entity {name} slot.hotbar.1 stone {BLOCKS}")
            srv.cmd(f"tp {name} {ox + 0.5} {oy} {oz + 0.5} {float(rng.uniform(-180, 180)):.1f} 0")
            time.sleep(1.0)
            t0, p0, r0 = time.time(), ag.stats["placed"], ag.stats["rejected"]
            ag.start()
            while ag.result is None and time.time() - t0 < RUN_SECONDS and th.is_alive():
                time.sleep(0.05)
            row = dict(run=i, gap=gap, result=ag.result or "stalled", seconds=round(time.time() - t0, 1),
                       placed=ag.stats["placed"] - p0, server_disagreed=ag.stats["rejected"] - r0)
            # The server's own word on where the player ended up.
            with srv.cv:
                cur = len(srv.lines)
            srv.cmd(f"tp {name} ~ ~ ~")
            m, _ = srv.wait_for(rf"Teleported {name} to (-?[\d.]+), ?(-?[\d.]+), ?(-?[\d.]+)", cur, 5)
            if m:
                row["server_pos"] = [float(v) for v in m.groups()]
            time.sleep(0.5)
            print(row, flush=True)
            out.append(row)
            if not th.is_alive():
                break
    finally:
        stop.set()
        time.sleep(0.5)
        moved = srv.count("moved wrongly|moved too quickly")
        srv.stop()
    rep = dict(runs=out, success=sum(r["result"] == "success" for r in out), moved_wrongly=moved, stats=ag.stats)
    print(json.dumps(rep, indent=1, default=str))
    if a.log:
        open(a.log, "w").write("\n".join(srv.lines))


if __name__ == "__main__":
    main()
