"""Policy vs policy on a real vanilla 1.8.9 server, refereed through the server console.

Starts the server, builds a walled arena matching the training rules, connects two agents
and plays rounds. Reports results and how well the live game agreed with the simulator
(server movement corrections, hit registration).

    python scripts/live_duel.py --a runs/duel/best.pt --b runs/duel/pool/snap_0000025.pt --rounds 20
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import tempfile
import threading
import time

PORT = 25601
HALF = 8            # arena half-width; must equal Rules.platform_half used in training
FLOOR_Y = 4         # feet height on default superflat
ROUND_SECONDS = 120
PROPS = f"""level-type=FLAT
online-mode=false
server-port={PORT}
spawn-monsters=false
spawn-animals=false
spawn-npcs=false
generate-structures=false
pvp=true
difficulty=1
gamemode=0
spawn-protection=0
max-tick-time=-1
network-compression-threshold=256
# Netty 4.0 native epoll in the 1.8.9 server resets connections on current JDKs.
use-native-transport=false
"""
ARMOR = ("slot.armor.head diamond_helmet", "slot.armor.chest diamond_chestplate",
         "slot.armor.legs diamond_leggings", "slot.armor.feet diamond_boots", "slot.hotbar.0 diamond_sword")


def agent_proc(name, ckpt, seed, stop, out):
    import torch
    torch.set_num_threads(1)
    from mcpvp.live.agent import LiveAgent
    trace = open(os.path.join(tempfile.gettempdir(), f"mcpvp-{name}.log"), "w")
    ag = LiveAgent("127.0.0.1", PORT, name, ckpt, arena=(0.0, FLOOR_Y, 0.0), seed=seed,
                   log=lambda *a: print(*a, file=trace, flush=True))
    out.put((name, ag.run(stop=stop.is_set)))


class Server:
    def __init__(self, jar, workdir):
        os.makedirs(workdir, exist_ok=True)
        open(os.path.join(workdir, "eula.txt"), "w").write("eula=true\n")
        open(os.path.join(workdir, "server.properties"), "w").write(PROPS)
        self.p = subprocess.Popen(["java", "-Xmx2G", "-jar", jar, "nogui"], cwd=workdir, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.lines, self.cv = [], threading.Condition()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            with self.cv:
                self.lines.append(line.rstrip())
                self.cv.notify_all()

    def cmd(self, c):
        self.p.stdin.write(c + "\n")
        self.p.stdin.flush()

    def wait_for(self, pattern, start=0, timeout=120):
        end, rx = time.time() + timeout, re.compile(pattern)
        with self.cv:
            i = start
            while True:
                while i < len(self.lines):
                    m = rx.search(self.lines[i])
                    i += 1
                    if m:
                        return m, i
                left = end - time.time()
                if left <= 0:
                    return None, i
                self.cv.wait(left)

    def count(self, pattern):
        rx = re.compile(pattern)
        with self.cv:
            return sum(bool(rx.search(l)) for l in self.lines)

    def stop(self):
        self.cmd("stop")
        self.p.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--jar", default=os.path.expanduser("~/data/mc189/server.jar"))
    ap.add_argument("--workdir", default=os.path.expanduser("~/data/mc189/live-server"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    srv = Server(a.jar, a.workdir)
    assert srv.wait_for(r"Done \(")[0], "server did not start"
    for c in ("gamerule naturalRegeneration false", "gamerule keepInventory true", "gamerule doDaylightCycle false",
              "gamerule sendCommandFeedback false", "time set 6000", f"setworldspawn 0 {FLOOR_Y} 0"):
        srv.cmd(c)
    ctx = mp.get_context("spawn")
    stop, out = ctx.Event(), ctx.Queue()
    names = ("AgentA", "AgentB")
    procs = [ctx.Process(target=agent_proc, args=(n, c, i, stop, out)) for i, (n, c) in enumerate(zip(names, (a.a, a.b)))]
    for p in procs:
        p.start()
    cur = 0
    for n in names:      # either may join first, so each search starts from the top of the log
        m, end = srv.wait_for(rf"{n} joined the game")
        assert m, f"{n} did not join"
        cur = max(cur, end)
    h, y = HALF, FLOOR_Y
    srv.cmd(f"tp AgentA -3 {y} 0")
    srv.cmd(f"tp AgentB 3 {y} 0")
    time.sleep(1.5)   # chunks around the arena must be loaded before /fill
    srv.cmd(f"fill {-h - 1} {y - 1} {-h - 1} {h} {y - 1} {h} minecraft:stone")
    srv.cmd(f"fill {-h} {y} {-h} {h - 1} {y + 3} {h - 1} minecraft:air")
    for x0, z0, x1, z1 in ((-h - 1, -h - 1, -h - 1, h), (h, -h - 1, h, h), (-h - 1, -h - 1, h, -h - 1), (-h - 1, h, h, h)):
        srv.cmd(f"fill {x0} {y} {z0} {x1} {y + 3} {z1} minecraft:glass")
    results = []
    for rnd in range(a.rounds):
        for n in names:
            for item in ARMOR:
                srv.cmd(f"replaceitem entity {n} {item}")
            srv.cmd(f"effect {n} clear")
            srv.cmd(f"effect {n} minecraft:saturation 1000000 255 true")
            srv.cmd(f"effect {n} minecraft:instant_health 1 20 true")
        time.sleep(0.3)
        flip = rnd % 2
        srv.cmd(f"tp {names[flip]} -3.0 {y} 0.0 -90 0")
        srv.cmd(f"tp {names[1 - flip]} 3.0 {y} 0.0 90 0")
        t0 = time.time()
        with srv.cv:
            cur = len(srv.lines)
        m, cur = srv.wait_for(r"(Agent[AB]) was slain by (Agent[AB])", cur, ROUND_SECONDS)
        results.append(dict(round=rnd, winner=m.group(2) if m else None, seconds=round(time.time() - t0, 1)))
        print(results[-1], flush=True)
        time.sleep(2.0)   # let the loser respawn
    stop.set()
    stats = dict(out.get(timeout=20) for _ in names)
    for p in procs:
        p.join(timeout=10)
    summary = dict(
        rounds=results,
        wins={n: sum(r["winner"] == n for r in results) for n in names},
        draws=sum(r["winner"] is None for r in results),
        moved_wrongly=srv.count("moved wrongly"), moved_too_quickly=srv.count("moved too quickly"),
        agents=stats, referee_teleports_per_agent=a.rounds + 1,
    )
    srv.stop()
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
