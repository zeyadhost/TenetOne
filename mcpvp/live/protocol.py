"""Minimal Minecraft 1.8.x (protocol 47) client connection for offline-mode servers.

Only the packets a vanilla client exchanges during a melee duel are implemented.
"""
from __future__ import annotations

import socket
import struct
import zlib

PROTOCOL = 47


def varint(v: int) -> bytes:
    v &= 0xFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def string(s: str) -> bytes:
    b = s.encode()
    return varint(len(b)) + b


class Reader:
    def __init__(self, data: bytes):
        self.d, self.i = data, 0

    def take(self, fmt):
        v = struct.unpack_from(">" + fmt, self.d, self.i)
        self.i += struct.calcsize(">" + fmt)
        return v if len(v) > 1 else v[0]

    def varint(self):
        v = 0
        for shift in range(0, 35, 7):
            b = self.d[self.i]
            self.i += 1
            v |= (b & 0x7F) << shift
            if not b & 0x80:
                break
        return v - (1 << 32) if v & (1 << 31) else v

    def string(self):
        n = self.varint()
        s = self.d[self.i:self.i + n].decode(errors="replace")
        self.i += n
        return s


class Connection:
    def __init__(self, host: str, port: int, name: str, timeout: float = 10.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = bytearray()
        self.threshold = -1
        self.send(0x00, varint(PROTOCOL) + string(host) + struct.pack(">H", port) + varint(2))
        self.send(0x00, string(name))
        while True:   # login state
            pid, r = self._read_blocking()
            if pid == 0x03:
                self.threshold = r.varint()
            elif pid == 0x02:
                break
            elif pid == 0x00:
                raise ConnectionError("login refused: " + r.string())
            elif pid == 0x01:
                raise ConnectionError("server is in online mode; this client supports offline-mode servers only")
        self.sock.setblocking(False)

    def send(self, pid: int, payload: bytes = b""):
        body = varint(pid) + payload
        if self.threshold >= 0:
            body = (varint(len(body)) + zlib.compress(body)) if len(body) >= self.threshold else b"\x00" + body
        self.sock.sendall(varint(len(body)) + body)

    def _frame(self):
        """Pop one complete packet from the buffer, or None."""
        n, shift = 0, 0
        for i in range(min(5, len(self.buf))):
            b = self.buf[i]
            n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                if len(self.buf) < i + 1 + n:
                    return None
                body = bytes(self.buf[i + 1:i + 1 + n])
                del self.buf[:i + 1 + n]
                if self.threshold >= 0:
                    r = Reader(body)
                    raw = r.varint()
                    body = zlib.decompress(body[r.i:]) if raw else body[r.i:]
                r = Reader(body)
                return r.varint(), r
        return None

    def _read_blocking(self):
        while True:
            f = self._frame()
            if f:
                return f
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("server closed the connection")
            self.buf += chunk

    def poll(self):
        """All packets received so far, without blocking."""
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise ConnectionError("server closed the connection")
                self.buf += chunk
        except BlockingIOError:
            pass
        out = []
        while (f := self._frame()) is not None:
            out.append(f)
        return out

    def close(self):
        self.sock.close()
