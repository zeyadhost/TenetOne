import socket
import struct
import threading
import zlib

from mcpvp.live.protocol import string, varint
from mcpvp.live.record import Recorder, _Stream, load


def _frame(pid, payload, threshold=-1):
    body = varint(pid) + payload
    if threshold >= 0:
        body = (varint(len(body)) + zlib.compress(body)) if len(body) >= threshold else b"\x00" + body
    return varint(len(body)) + body


def test_stream_splits_packets_fed_one_byte_at_a_time():
    s, got = _Stream(), []
    data = _frame(0x06, b"abc") + _frame(0x0A, b"") + _frame(0x04, b"x" * 300)
    for i in range(len(data)):
        got += list(s.feed(data[i:i + 1]))
    assert got == [(0x06, b"abc"), (0x0A, b""), (0x04, b"x" * 300)]


def test_stream_reads_compressed_framing():
    s = _Stream()
    s.threshold = 64
    data = _frame(0x03, b"\x01", 64) + _frame(0x06, b"y" * 500, 64)
    assert list(s.feed(data)) == [(0x03, b"\x01"), (0x06, b"y" * 500)]


def test_relay_passes_bytes_untouched_and_records_play_packets(tmp_path):
    upstream = socket.socket()
    upstream.bind(("127.0.0.1", 0))
    upstream.listen(1)
    seen = bytearray()
    to_client = _frame(0x03, varint(64)) + _frame(0x02, string("uuid") + string("Tester"), 64) \
        + _frame(0x06, struct.pack(">f", 20.0) + varint(20) + struct.pack(">f", 5.0), 64) \
        + _frame(0x21, b"chunk data that is not recorded", 64)

    def serve():
        c, _ = upstream.accept()
        while len(seen) < len(hello):   # a real server answers the login only after reading it
            seen.extend(c.recv(4096))
        c.sendall(to_client)
        while chunk := c.recv(4096):
            seen.extend(chunk)
        c.close()

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    hello = _frame(0x00, varint(47) + string("localhost") + struct.pack(">H", port) + varint(2)) \
        + _frame(0x00, string("Tester"))
    t = threading.Thread(target=serve)
    t.start()
    rec = Recorder(port, upstream.getsockname()[1], str(tmp_path), host="127.0.0.1", meta=dict(kit="test"))
    cl = socket.create_connection(("127.0.0.1", port))
    cl.sendall(hello)
    got = bytearray()
    while len(got) < len(to_client):
        got.extend(cl.recv(4096))
    play = _frame(0x0A, b"", 64) + _frame(0x04, struct.pack(">ddd?", 1.0, 4.0, 2.0, True), 64) \
        + _frame(0x01, string("chat is not recorded"), 64)
    cl.sendall(play)
    rec.mark("round_start", round=1)
    cl.shutdown(socket.SHUT_WR)
    t.join(timeout=10)
    cl.close()
    rec.close()
    assert bytes(got) == to_client and bytes(seen) == hello + play
    head, events = load(rec.path)
    assert head["name"] == "Tester" and head["kit"] == "test"
    # The two directions are relayed by separate threads, so only order within one is fixed.
    ids = lambda d: [e["id"] for e in events if e.get("d") == d]
    assert ids("s") == [0x06] and ids("c") == [0x0A, 0x04]
    move = next(e for e in events if e.get("id") == 0x04)
    assert struct.unpack(">ddd?", move["p"]) == (1.0, 4.0, 2.0, True)
    assert any(e.get("mark") == "round_start" for e in events)
