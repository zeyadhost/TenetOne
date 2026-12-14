#!/usr/bin/env bash
# Regenerate tests/golden/traces.jsonl from the real Minecraft 1.8.9 server classes.
# Needs MC189=<dir with server-mcp.jar> (see docs/setup.md); Mojang jars are never committed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); MC=${MC189:-$HOME/data/mc189}; W=$MC/golden-run
mkdir -p "$W/cls" && cd "$W"
python3 "$ROOT/scripts/gen_scenarios.py" > scen.txt
javac -nowarn -cp "$MC/server-mcp.jar" -d cls "$ROOT/harness/java/Golden.java"
echo eula=true > eula.txt
printf 'level-type=FLAT\nonline-mode=false\nserver-port=25599\nspawn-monsters=false\nspawn-animals=false\nspawn-npcs=false\ngenerate-structures=false\npvp=true\nmax-tick-time=-1\n' > server.properties
java -cp "cls:$MC/server-mcp.jar" Golden scen.txt "$ROOT/tests/golden/traces.jsonl" > run.log 2>&1 || { tail -30 run.log; exit 1; }
cp scen.txt "$ROOT/tests/golden/scenarios.txt"; wc -l "$ROOT/tests/golden/traces.jsonl"
