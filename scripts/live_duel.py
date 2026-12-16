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

import numpy as np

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
BOX_HITS = 100      # boxing: first to this many hits takes the round
BOX_ROUND_SECONDS = 900
BOX_KIT = ("slot.hotbar.0 diamond_sword",)
# Resistance V takes all damage out of a hit and leaves its knockback and hurt time alone.
BOX_EFFECTS = ("minecraft:resistance 1000000 4 true", "minecraft:saturation 1000000 255 true")
SIDEBAR = "hits"
BOX_MARK_X = 3.0   # blocks from the midpoint each boxer starts a round at
TRACE_ENV = "MCPVP_TRACE"   # set to 1 to log every agent tick to the temp folder
ARMOR = ("slot.armor.head diamond_helmet", "slot.armor.chest diamond_chestplate",
         "slot.armor.legs diamond_leggings", "slot.armor.feet diamond_boots", "slot.hotbar.0 diamond_sword")


def boxing_rules():
    from mcpvp.sim.duel import Rules
    return Rules(open=True, damage_enabled=False, max_ticks=2400)


def count_hits(agent, hits):
    """Make `agent` add to `hits` (shared ints: landed, taken) as the server shows each hit."""
    def on_hit(side):
        with hits.get_lock():
            hits[side] += 1
    agent.on_hit = on_hit


def agent_proc(name, ckpt, seed, stop, out, boxing=False, hits=None):
    import torch
    torch.set_num_threads(1)
    from mcpvp.live.agent import LiveAgent
    trace = open(os.path.join(tempfile.gettempdir(), f"mcpvp-{name}.log"), "w")
    ag = LiveAgent("127.0.0.1", PORT, name, ckpt, arena=(0.0, FLOOR_Y, 0.0), seed=seed,
                   rules=boxing_rules() if boxing else None,
                   log=lambda *a: print(*a, file=trace, flush=True))
    if hits is not None:
        count_hits(ag, hits)
    if os.environ.get(TRACE_ENV):
        # One line per tick: what the agent saw and what its hand did, for comparing with a human.
        def tick_trace(inp):
            e, st = ag.env, ag.stats
            print("tick", st["ticks"], "since_tp", int(ag.sim.t[0]), "dist", round(float(e.dist[0, 0]), 2),
                  "yaw_err", round(float(e.yaw_err[0, 0]), 1), "pitch_err", round(float(e.pitch_err[0, 0]), 1),
                  "turn", round(float(inp[7][0, 0]), 2), round(float(inp[8][0, 0]), 2), "fwd", int(inp[0][0, 0]),
                  "strafe", int(inp[1][0, 0]), "jump", int(inp[2][0, 0]), "sprint", int(inp[3][0, 0]),
                  "click", int(inp[5][0, 0]), "opp_hurt", st["opp_hurt"], "own_hurt", st["own_hurt"],
                  "use", int(inp[6][0, 0]), "sneak", int(inp[4][0, 0]), "pos", np.round(ag.sim.pos[0, 0], 4).tolist(),
                  "mot", np.round(ag.sim.mot[0, 0], 4).tolist(), "gnd", int(ag.sim.on_ground[0, 0]),
                  "spr", int(ag.sim.sprint[0, 0]), "t", round(time.time() % 3600, 2),
                  file=trace, flush=True)
        ag.on_inputs = tick_trace
    out.put((name, ag.run(stop=stop.is_set)))


def box_start(srv, left, right, y=FLOOR_Y):
    """Put both players on their marks, 6 blocks apart and facing each other, where `left` stands.

    The open floor is the same everywhere, so the round starts where the last one ended. Pulling both
    back to a fixed spot from far out makes a 1.8 server hide them from each other until one has
    moved 4+ blocks, which two players waiting to see each other never do.
    """
    srv.cmd(f"tp {right} {left}")
    srv.cmd(f"tp {left} ~ {y} ~ -90 0")
    srv.cmd(f"tp {right} ~{2 * BOX_MARK_X} {y} ~ 90 0")


def box_kit(srv, names):
    for n in names:
        srv.cmd(f"gamemode 0 {n}")
        srv.cmd(f"clear {n}")
        for item in BOX_KIT:
            srv.cmd(f"replaceitem entity {n} {item}")
        srv.cmd(f"effect {n} clear")
        for e in BOX_EFFECTS:
            srv.cmd(f"effect {n} {e}")


def box_round(srv, hits, names, target, timeout=BOX_ROUND_SECONDS, gone=None, poll=0.05):
    """Referee one boxing round from `hits` = (hits by names[1] on names[0], hits by names[0] on names[1]).

    `hits` is the count the agent `names[1]` reads off the server. Returns (winner or None, score).
    """
    with hits.get_lock():
        hits[0] = hits[1] = 0
    with srv.cv:
        cur = len(srv.lines)
    shown, end = None, time.time() + timeout
    while time.time() < end:
        score = {names[0]: hits[1], names[1]: hits[0]}
        if score != shown:
            for n in names:
                if shown is None or score[n] != shown[n]:
                    srv.cmd(f"scoreboard players set {n} {SIDEBAR} {score[n]}")
            shown = score
        lead = max(score, key=score.get)
        if score[lead] >= target:
            return lead, score
        if gone:
            m, cur = srv.wait_for(gone, cur, poll)
            if m:
                return None, score
        else:
            time.sleep(poll)
    return None, shown


def wait_death_quiet(srv, start, quiet=2.5, timeout=15.0):
    """Wait until no new death message has appeared for `quiet` seconds.

    A round can end while the winner is also about to die. Three fixed seconds is then not
    enough for the second death screen (up to 20 ticks) plus the human-like respawn click
    (up to 17 ticks), so the next referee teleport can catch a still-dead client.
    """
    rx, end, seen = re.compile(r"Agent[AB] was slain by"), time.time() + timeout, start
    last = time.time()
    with srv.cv:
        while time.time() < end:
            while seen < len(srv.lines):
                if rx.search(srv.lines[seen]):
                    last = time.time()
                seen += 1
            left = quiet - (time.time() - last)
            if left <= 0:
                return
            srv.cv.wait(min(0.1, left, max(0.0, end - time.time())))


def fill(srv, box, block, tries=20):
    """/fill that waits for the server's answer: it fails silently while the chunks are still loading."""
    for _ in range(tries):
        with srv.cv:
            cur = len(srv.lines)
        srv.cmd(f"fill {box} {block}")
        m, _ = srv.wait_for(r"blocks filled|Cannot place blocks|not loaded", cur, 5)
        if m and "filled" in m.group(0):
            return
        time.sleep(0.5)
    raise RuntimeError(f"could not fill {box} with {block}")


def box_setup(srv):
    # A world left over from duel mode still has its glass walls.
    h, y = HALF, FLOOR_Y
    fill(srv, f"{-h - 1} {y} {-h - 1} {h} {y + 3} {h}", "minecraft:air")
    srv.cmd(f"scoreboard objectives add {SIDEBAR} dummy Hits")
    srv.cmd(f"scoreboard objectives setdisplay sidebar {SIDEBAR}")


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
    ap.add_argument("--console", action="append", default=[], metavar="CMD",
                    help="server console command to run once both agents joined (repeatable)")
    ap.add_argument("--log", default=None, help="write the whole server console here (anti-cheat alerts land in it)")
    ap.add_argument("--boxing", type=int, default=0, metavar="HITS", help="boxing on open ground: first to HITS hits")
    a = ap.parse_args()
    srv = Server(a.jar, a.workdir)
    assert srv.wait_for(r"Done \(")[0], "server did not start"
    for c in ("gamerule naturalRegeneration false", "gamerule keepInventory true", "gamerule doDaylightCycle false",
              "gamerule sendCommandFeedback false", "time set 6000", f"setworldspawn 0 {FLOOR_Y} 0"):
        srv.cmd(c)
    ctx = mp.get_context("spawn")
    stop, out = ctx.Event(), ctx.Queue()
    names = ("AgentA", "AgentB")
    # AgentB is the referee's eyes in boxing: it sees every hit either way.
    hits = ctx.Array("i", 2) if a.boxing else None
    procs = [ctx.Process(target=agent_proc, args=(n, c, i, stop, out, bool(a.boxing), hits if i else None)) for i, (n, c) in enumerate(zip(names, (a.a, a.b)))]
    for p in procs:
        p.start()
    cur = 0
    for n in names:      # either may join first, so each search starts from the top of the log
        m, end = srv.wait_for(rf"{n}(\[\S*\])? (joined the game|logged in)")
        assert m, f"{n} did not join"
        cur = max(cur, end)
    h, y = HALF, FLOOR_Y
    srv.cmd(f"tp AgentA -3 {y} 0")
    srv.cmd(f"tp AgentB 3 {y} 0")
    time.sleep(1.5)   # chunks around the arena must be loaded before /fill
    if a.boxing:
        box_setup(srv)
    else:
        fill(srv, f"{-h - 1} {y - 1} {-h - 1} {h} {y - 1} {h}", "minecraft:stone")
        fill(srv, f"{-h} {y} {-h} {h - 1} {y + 3} {h - 1}", "minecraft:air")
        for x0, z0, x1, z1 in ((-h - 1, -h - 1, -h - 1, h), (h, -h - 1, h, h), (-h - 1, -h - 1, h, -h - 1), (-h - 1, h, h, h)):
            fill(srv, f"{x0} {y} {z0} {x1} {y + 3} {z1}", "minecraft:glass")
    for c in a.console:
        srv.cmd(c)
    results = []
    for rnd in range(a.rounds if a.boxing else 0):
        box_kit(srv, names)
        time.sleep(0.3)
        box_start(srv, "AgentA", "AgentB")
        t0 = time.time()
        winner, score = box_round(srv, hits, names, a.boxing)
        results.append(dict(round=rnd, winner=winner, score=score, seconds=round(time.time() - t0, 1)))
        print(results[-1], flush=True)
    if a.boxing:
        # Leave them where a walled match on the same world expects to find them at login.
        srv.cmd(f"tp AgentA -3.0 {y} 0.0")
        srv.cmd(f"tp AgentB 3.0 {y} 0.0")
        time.sleep(0.5)
    for rnd in range(0 if a.boxing else a.rounds):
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
        wait_death_quiet(srv, cur)   # let every death screen reach its respawn click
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
    if a.log:
        with srv.cv:
            open(a.log, "w").write("\n".join(srv.lines) + "\n")
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
