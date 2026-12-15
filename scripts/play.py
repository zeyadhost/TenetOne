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


def agent_proc(port, ckpt, stop):
    import torch
    torch.set_num_threads(1)
    from mcpvp.live.agent import LiveAgent
    LiveAgent("127.0.0.1", port, AGENT, ckpt, arena=(0.0, ld.FLOOR_Y, 0.0)).run(stop=stop.is_set)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default=os.path.join(here, "best.pt"))
    ap.add_argument("--workdir", default=os.path.join(here, "play-server"))
    ap.add_argument("--jar", default=None, help="vanilla 1.8.9 server jar; downloaded from Mojang if absent")
    ap.add_argument("--port", type=int, default=25565)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    if not os.path.exists(a.checkpoint):
        sys.exit(f"checkpoint not found: {a.checkpoint}")
    jar = os.path.abspath(a.jar or os.path.join(a.workdir, "server.jar"))
    fetch_server(jar)
    ld.PROPS = ld.PROPS.replace(f"server-port={ld.PORT}", f"server-port={a.port}")
    srv = ld.Server(jar, a.workdir)
    if not srv.wait_for(r"Done \(")[0]:
        sys.exit("server did not start; see " + os.path.join(a.workdir, "logs", "latest.log"))
    y, h = ld.FLOOR_Y, ld.HALF
    for c in ("gamerule naturalRegeneration false", "gamerule keepInventory true", "gamerule doDaylightCycle false",
              "gamerule sendCommandFeedback false", "time set 6000", f"setworldspawn 0 {y} 0"):
        srv.cmd(c)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    bot = ctx.Process(target=agent_proc, args=(a.port, a.checkpoint, stop), daemon=True)
    bot.start()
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
        srv.cmd(f"fill {-h - 1} {y - 1} {-h - 1} {h} {y - 1} {h} minecraft:stone")
        srv.cmd(f"fill {-h} {y} {-h} {h - 1} {y + 3} {h - 1} minecraft:air")
        for x0, z0, x1, z1 in ((-h - 1, -h - 1, -h - 1, h), (h, -h - 1, h, h), (-h - 1, -h - 1, h, -h - 1), (-h - 1, h, h, h)):
            srv.cmd(f"fill {x0} {y} {z0} {x1} {y + 3} {z1} minecraft:glass")
        score = {human: 0, AGENT: 0}
        for rnd in range(a.rounds):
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
            with srv.cv:
                cur = len(srv.lines)
            names = f"({human}|{AGENT})"
            m, cur = srv.wait_for(rf"{names} was slain by {names}|{human} left the game", cur, ld.ROUND_SECONDS)
            if m and m.group(2):
                score[m.group(2)] += 1
            elif m:
                print(f"{human} left", flush=True)
                break
            print(f"round {rnd + 1}: {m.group(2) if m else 'draw (time)'}   score {score}", flush=True)
            srv.cmd(f"say {human} {score[human]} - {score[AGENT]} {AGENT}. respawn if you died")
            time.sleep(RESPAWN_SECONDS)
        print("final", score, "| moved wrongly:", srv.count("moved wrongly"), flush=True)
    finally:
        stop.set()
        bot.join(timeout=10)
        srv.stop()


if __name__ == "__main__":
    main()
