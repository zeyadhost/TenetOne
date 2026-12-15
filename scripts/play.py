"""Fight a trained checkpoint yourself on a local vanilla 1.8.9 server.

Starts the server in offline mode, waits for you to join with a 1.8.9 client, builds the
walled arena the agent trained in, gives both players the training kit and runs rounds.

    python scripts/play.py --checkpoint best.pt

Then join `localhost` from Minecraft 1.8.9 (Multiplayer > Direct Connect).
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import live_duel as ld  # noqa: E402

SERVER_SHA1 = "b58b2ceb36e01bcd8dbf49c8fb66c55a9f0676cd"
SERVER_URL = f"https://launcher.mojang.com/v1/objects/{SERVER_SHA1}/server.jar"
AGENT = "Agent"
JOIN_TIMEOUT = 3600        # seconds to wait for the human to connect
INTERNAL_PORT_OFFSET = 1   # the real server listens here, above --port, when recording
BOX_BREAK_SECONDS = 3.0    # pause between boxing rounds
RESPAWN_SECONDS = 6.0      # time for the loser to click Respawn before the next round


def fetch_server(path):
    """Download Mojang's 1.8.9 server jar and refuse anything that is not that exact file."""
    if not os.path.exists(path):
        print(f"downloading the 1.8.9 server to {path}", flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(SERVER_URL, path + ".tmp")
        os.replace(path + ".tmp", path)
    if hashlib.sha1(open(path, "rb").read()).hexdigest() != SERVER_SHA1:
        sys.exit(f"{path} is not the vanilla 1.8.9 server jar; delete it and run again")


def agent_proc(port, ckpt, stop, hits=None):
    import torch
    torch.set_num_threads(1)
    from mcpvp.live.agent import LiveAgent
    ag = LiveAgent("127.0.0.1", port, AGENT, ckpt, arena=(0.0, ld.FLOOR_Y, 0.0),
                   rules=ld.boxing_rules() if hits is not None else None)
    if hits is not None:
        ld.count_hits(ag, hits)
    ag.run(stop=stop.is_set)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default=os.path.join(here, "best.pt"))
    ap.add_argument("--workdir", default=os.path.join(here, "play-server"))
    ap.add_argument("--jar", default=None, help="vanilla 1.8.9 server jar; downloaded from Mojang if absent")
    ap.add_argument("--port", type=int, default=25565)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--mode", choices=("boxing", "duel"), default="boxing",
                    help="boxing: open flat ground, no damage, first to --hits hits; duel: armor, walled arena, to the death")
    ap.add_argument("--hits", type=int, default=ld.BOX_HITS, help="hits that win a boxing round")
    ap.add_argument("--recordings", default=os.path.join(here, "recordings"),
                    help="folder for recordings of your play, used to teach the agent human style")
    ap.add_argument("--no-record", action="store_true", help="do not record your play")
    a = ap.parse_args()
    if not os.path.exists(a.checkpoint):
        sys.exit(f"checkpoint not found: {a.checkpoint}")
    jar = os.path.abspath(a.jar or os.path.join(a.workdir, "server.jar"))
    fetch_server(jar)
    # You join on --port; with recording on, that is a relay in front of the real server.
    server_port = a.port if a.no_record else a.port + INTERNAL_PORT_OFFSET
    ld.PROPS = ld.PROPS.replace(f"server-port={ld.PORT}", f"server-port={server_port}")
    srv = ld.Server(jar, a.workdir)
    if not srv.wait_for(r"Done \(")[0]:
        sys.exit("server did not start; see " + os.path.join(a.workdir, "logs", "latest.log"))
    y, h = ld.FLOOR_Y, ld.HALF
    for c in ("gamerule naturalRegeneration false", "gamerule keepInventory true", "gamerule doDaylightCycle false",
              "gamerule sendCommandFeedback false", "time set 6000", f"setworldspawn 0 {y} 0"):
        srv.cmd(c)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    boxing = a.mode == "boxing"
    hits = ctx.Array("i", 2) if boxing else None   # read off the server by the agent: (it landed, it took)
    bot = ctx.Process(target=agent_proc, args=(server_port, a.checkpoint, stop, hits), daemon=True)
    bot.start()
    rec = None
    if not a.no_record:
        from mcpvp.live.record import Recorder
        rec = Recorder(a.port, server_port, a.recordings,
                       meta=dict(arena=[0.0, float(y), 0.0], half=h, mode=a.mode,
                                 kit="diamond sword, no damage" if boxing else "diamond armor, diamond sword",
                                 opponent=AGENT, checkpoint=os.path.basename(a.checkpoint)))
    note = (lambda *k, **kw: rec.mark(*k, **kw)) if rec else (lambda *k, **kw: None)
    try:
        m, cur = srv.wait_for(rf"{AGENT} joined the game")
        if not m:
            sys.exit("the agent could not join the server")
        srv.cmd(f"tp {AGENT} 3 {y} 0")
        print(f"\nready: join  localhost:{a.port}  with Minecraft 1.8.9\n", flush=True)
        human = None
        while human in (None, AGENT):
            m, cur = srv.wait_for(r"\]: (\w+) joined the game", cur, JOIN_TIMEOUT)
            if not m:
                sys.exit("nobody joined")
            human = m.group(1)
        print(f"{human} joined", flush=True)
        srv.cmd(f"tp {human} -3 {y} 0")
        time.sleep(1.5)   # chunks around the arena must be loaded before /fill
        score = {human: 0, AGENT: 0}
        if boxing:
            ld.box_setup(srv)
        else:
            srv.cmd(f"fill {-h - 1} {y - 1} {-h - 1} {h} {y - 1} {h} minecraft:stone")
            srv.cmd(f"fill {-h} {y} {-h} {h - 1} {y + 3} {h - 1} minecraft:air")
            for x0, z0, x1, z1 in ((-h - 1, -h - 1, -h - 1, h), (h, -h - 1, h, h), (-h - 1, -h - 1, h, -h - 1), (-h - 1, h, h, h)):
                srv.cmd(f"fill {x0} {y} {z0} {x1} {y + 3} {z1} minecraft:glass")
        for rnd in range(a.rounds if boxing else 0):
            ld.box_kit(srv, (human, AGENT))
            srv.cmd(f"tp {human} -3.0 {y} 0.0 -90 0")
            srv.cmd(f"tp {AGENT} 3.0 {y} 0.0 90 0")
            srv.cmd(f"say round {rnd + 1} of {a.rounds}: first to {a.hits} hits")
            note("round_start", round=rnd + 1)
            winner, tally = ld.box_round(srv, hits, (human, AGENT), a.hits, gone=rf"{human} left the game")
            note("round_end", round=rnd + 1, winner=winner, hits=tally)
            if winner is None and tally[human] < a.hits and srv.count(rf"{human} left the game"):
                print(f"{human} left", flush=True)
                break
            if winner:
                score[winner] += 1
            print(f"round {rnd + 1}: {winner or 'draw (time)'}  hits {tally}   score {score}", flush=True)
            srv.cmd(f"say {human} {score[human]} - {score[AGENT]} {AGENT}")
            time.sleep(BOX_BREAK_SECONDS)
        for rnd in range(0 if boxing else a.rounds):
            for n in (human, AGENT):
                srv.cmd(f"gamemode 0 {n}")
                for item in ld.ARMOR:
                    srv.cmd(f"replaceitem entity {n} {item}")
                srv.cmd(f"effect {n} clear")
                srv.cmd(f"effect {n} minecraft:saturation 1000000 255 true")
                srv.cmd(f"effect {n} minecraft:instant_health 1 20 true")
            srv.cmd(f"tp {human} -3.0 {y} 0.0 -90 0")
            srv.cmd(f"tp {AGENT} 3.0 {y} 0.0 90 0")
            srv.cmd(f"say round {rnd + 1} of {a.rounds}: fight")
            note("round_start", round=rnd + 1)
            with srv.cv:
                cur = len(srv.lines)
            names = f"({human}|{AGENT})"
            m, cur = srv.wait_for(rf"{names} was slain by {names}|{human} left the game", cur, ld.ROUND_SECONDS)
            note("round_end", round=rnd + 1, winner=m.group(2) if m and m.group(2) else None)
            if m and m.group(2):
                score[m.group(2)] += 1
            elif m:
                print(f"{human} left", flush=True)
                break
            print(f"round {rnd + 1}: {m.group(2) if m else 'draw (time)'}   score {score}", flush=True)
            srv.cmd(f"say {human} {score[human]} - {score[AGENT]} {AGENT}. respawn if you died")
            time.sleep(RESPAWN_SECONDS)
        print("final", score, "| moved wrongly:", srv.count("moved wrongly"), flush=True)
        if rec and rec.path:
            print("your play was recorded to", rec.path, flush=True)
    finally:
        stop.set()
        bot.join(timeout=10)
        srv.stop()
        if rec:
            rec.close()


if __name__ == "__main__":
    main()
