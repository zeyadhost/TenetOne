# TenetOne recorder agent

A Java-agent recorder for real Minecraft 1.8.9 server fights.

It does **not** read keyboard state and it does not scrape guessed JVM field offsets. It injects a tiny
Netty tap inside the Minecraft client, before outbound packets are encrypted and after inbound packets are
decrypted. That records what the game actually exchanged:

- the player's position, look direction and ground state;
- swings, use-entity attacks, block start/stop, sprint and sneak packets;
- server-side entity spawns, positions, velocities, teleports, head rotation, hurt status and metadata;
- player-list names, health/food packets and disconnects;
- block-change packets for later arena reconstruction.

The output is the same JSON-lines packet format as `mcpvp.live.record`, with
`source: "client-java-agent"`. Because the tap is inside the client, it is designed to work on ordinary
online-mode servers as well as offline-mode servers.

## Install once

Copy `tenetone-recorder-agent.jar` somewhere stable, for example:

```text
C:\TenetOneRecorder\tenetone-recorder-agent.jar
```

In the vanilla Minecraft Launcher, edit the 1.8.9 installation → **More Options** → **JVM Arguments**, and add:

```text
-javaagent:C:\TenetOneRecorder\tenetone-recorder-agent.jar
```

Keep the existing `-Xmx...` argument; add this one without removing it.

For Lunar Client, this belongs in the launch/profile **Custom JVM Arguments** field, not in **Java Path**/the
`badlion-java-path` setting. The launch log must show the `-javaagent:` line as a custom JVM argument; if it says
`Custom JVM Arguments: N/A`, the recorder is not loaded.

When the agent does load, it writes `%USERPROFILE%\TenetOneRecordings\agent.log` with `agent installed`,
`hooked Netty channel pipelines`, and later `tapped ...` lines. If Minecraft is running but no recording appears,
send that file together with the launcher log.

## Use

1. Start Minecraft 1.8.9 through that installation.
2. A small "TenetOne recorder" window opens beside the game.
3. Join the duel server. The recorder opens a `.jsonl` automatically at play-state login.
4. Use **pause/record** to gate a fight, and **mark** to insert a manual event marker.
5. Files land in `%USERPROFILE%\TenetOneRecordings`.

Scan a finished recording from the repository root with:

```bash
.venv/bin/python tools/scanrec.py path/to/recording.jsonl --out summary.json
```

The scan reports close-range click rate, click intervals and burst lengths, active-second click counts,
approximate aim error at clicks, hurt/velocity events, entity counts and parse errors. It is packet analysis,
not a full terrain-aware replay conversion.

The window can be closed; recording continues until Minecraft exits. If the game is already running when the
agent was not loaded, it will not attach — this version is launch-time injection, not a double-click process
attach.

## Options

The default output is `%USERPROFILE%\TenetOneRecordings` and the UI is enabled. Advanced users can pass an
agent argument to override them:

```text
-javaagent:C:\TenetOneRecorder\tenetone-recorder-agent.jar="dir=C:\MCRecordings;ui=true;record=true"
```

## What it does not do yet

- It records packets, not a rendered video or the client keyboard scan codes.
- It does not decode a full arena; only selected block-change packets are stored.
- It does not yet auto-convert arbitrary-server recordings into training labels. The packet data needed for
  entity reconstruction is present; conversion is separate work.
- It is a client modification. Use it where the account and server rules permit instrumentation.

## Build from source

`build.sh` compiles a Java 8 agent and bundles Javassist for bytecode instrumentation. Netty is compile-only;
the game supplies it at runtime. Provide dependencies through `JAVASSIST_JAR` and `NETTY_DIR` or put them in
`agent/recorder/lib`.
