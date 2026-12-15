"""Record a human's 1.8.9 play as the packets their own client exchanged with the server.

A transparent TCP relay sits between the player's unmodified client and an offline-mode
server. Bytes pass through untouched; a copy is parsed and the packets that describe what
the player did and what they could see are written to a JSON-lines file. Nothing is added
to the game and no client mod is needed, so the recording is exactly ordinary play.

File layout: one JSON object per line.
    {"v": 1, "name": ..., "started": unix_seconds, ...}        header
    {"t": seconds, "d": "c"|"s", "id": packet_id, "p": hex}     packet, c = from the client
    {"t": seconds, "mark": text, ...}                           referee marker (round start, result)
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import zlib

from mcpvp.live.protocol import Reader

FORMAT_VERSION = 1
# Play-state packets worth keeping. Client: use entity, the four movement packets, digging
# (releases a block), block placement (starts one), held slot, swing, entity action
# (sprint and sneak). Server: join, health, position correction, held slot, player spawn,
# velocity, entity removal, the four entity movement packets, teleport, head look, status
# (hurt), metadata (blocking), equipment, respawn.
CLIENT_KEEP = frozenset({0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B})
SERVER_KEEP = frozenset({0x01, 0x04, 0x06, 0x07, 0x08, 0x09, 0x0C, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
                         0x19, 0x1A, 0x1C})
SET_COMPRESSION_PLAY = 0x46
MAX_FRAME = 1 << 21          # the protocol's own limit on a packet's length
RELAY_CHUNK = 65536


class _Stream:
    """Splits one direction of a connection into packets as bytes arrive."""

    def __init__(self):
        self.buf = bytearray()
        self.threshold = -1
        self.broken = False   # a frame we cannot parse; relaying continues, recording stops

    def feed(self, data):
        if self.broken:
            return
        self.buf += data
        while True:
            n, shift, used = 0, 0, 0
            for i in range(min(5, len(self.buf))):
                b = self.buf[i]
                n |= (b & 0x7F) << shift
                shift += 7
                if not b & 0x80:
                    used = i + 1
                    break
            if not used:
                self.broken = len(self.buf) >= 5
                return
            if n > MAX_FRAME:
                self.broken = True
                return
            if len(self.buf) < used + n:
                return
            body = bytes(self.buf[used:used + n])
            del self.buf[:used + n]
            try:
                if self.threshold >= 0:
                    r = Reader(body)
                    raw = r.varint()
                    body = zlib.decompress(body[r.i:]) if raw else body[r.i:]
                r = Reader(body)
                yield r.varint(), body[r.i:]
            except (zlib.error, IndexError):
                self.broken = True
                return


class Recorder:
    """Relay `listen_port` to the server on `server_port`, recording every login session."""

    def __init__(self, listen_port, server_port, out_dir, host="0.0.0.0", server_host="127.0.0.1", meta=None):
        self.server = (server_host, server_port)
        self.out_dir, self.meta = out_dir, dict(meta or {})
        self.lock = threading.Lock()
        self.file, self.path, self.t0 = None, None, 0.0
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, listen_port))
        self.sock.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    # ------------------------------------------------------------------ file
    def _open(self, name):
        with self.lock:
            if self.file:
                self.file.close()
            os.makedirs(self.out_dir, exist_ok=True)
            self.path = os.path.join(self.out_dir, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
            self.file = open(self.path, "w")
            self.t0 = time.perf_counter()
            self.file.write(json.dumps(dict(v=FORMAT_VERSION, name=name, started=time.time(), **self.meta)) + "\n")

    def _write(self, obj):
        with self.lock:
            if self.file:
                obj = dict(t=round(time.perf_counter() - self.t0, 4), **obj)
                self.file.write(json.dumps(obj) + "\n")

    def mark(self, text, **fields):
        """Referee note in the recording, e.g. a round starting or its winner."""
        self._write(dict(mark=text, **fields))
        with self.lock:
            if self.file:
                self.file.flush()

    def close(self):
        self.sock.close()
        with self.lock:
            if self.file:
                self.file.close()
                self.file = None

    # ----------------------------------------------------------------- relay
    def _accept(self):
        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._session, args=(client,), daemon=True).start()

    def _session(self, client):
        try:
            server = socket.create_connection(self.server, timeout=10.0)
        except OSError:
            client.close()
            return
        server.settimeout(None)
        for s in (client, server):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # handshake -> login -> play; a status ping never leaves "handshake" and is not recorded
        state = dict(phase="handshake", up=_Stream(), down=_Stream())
        threading.Thread(target=self._pump, args=(server, client, state, "s"), daemon=True).start()
        self._pump(client, server, state, "c")

    def _pump(self, src, dst, state, side):
        stream = state["up" if side == "c" else "down"]
        try:
            while True:
                data = src.recv(RELAY_CHUNK)
                if not data:
                    break
                # Parsed before forwarding: the other direction's reply to these bytes must find
                # the login state (name, phase, compression) already updated. It costs microseconds.
                try:
                    for pid, payload in stream.feed(data):
                        self._packet(state, side, pid, payload)
                except Exception:           # a recorder fault must never break the game
                    stream.feed = lambda _data: ()
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if side == "c" and state["phase"] == "play":
                self.mark("disconnect")

    def _packet(self, state, side, pid, payload):
        phase = state["phase"]
        if phase == "handshake":
            if side == "c" and pid == 0x00:
                r = Reader(payload)
                r.varint(), r.string(), r.take("H")
                state["phase"] = "login" if r.varint() == 2 else "status"
        elif phase == "login":
            if side == "c" and pid == 0x00:
                state["name"] = Reader(payload).string()
            elif side == "s" and pid == 0x03:
                # Both directions switch to the compressed framing after this packet.
                state["up"].threshold = state["down"].threshold = Reader(payload).varint()
            elif side == "s" and pid == 0x02:
                state["phase"] = "play"
                self._open(state.get("name", "player"))
        elif phase == "play":
            if side == "s" and pid == SET_COMPRESSION_PLAY:
                state["up"].threshold = state["down"].threshold = Reader(payload).varint()
            elif pid in (CLIENT_KEEP if side == "c" else SERVER_KEEP):
                self._write(dict(d=side, id=pid, p=payload.hex()))


def load(path):
    """Header and event list of one recording; packet payloads come back as bytes."""
    with open(path) as f:
        head = json.loads(f.readline())
        if head.get("v") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported recording version {head.get('v')}")
        events = [json.loads(line) for line in f if line.strip()]
    for e in events:
        if "p" in e:
            e["p"] = bytes.fromhex(e["p"])
    return head, events
