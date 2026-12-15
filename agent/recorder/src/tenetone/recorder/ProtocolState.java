package tenetone.recorder;

import java.nio.charset.StandardCharsets;

final class ProtocolState {
    private String phase = "handshake";
    private String name = "player";
    private String server = "unknown";
    private boolean opened;

    Packet packet(boolean outbound, int id, byte[] payload) {
        try {
            if ("handshake".equals(phase)) {
                if (outbound && id == 0x00) {
                    Buf r = new Buf(payload);
                    r.varint();
                    String host = r.string();
                    int port = r.u16();
                    server = host + ":" + port;
                    int next = r.varint();
                    phase = next == 2 ? "login" : "status";
                }
            } else if ("login".equals(phase)) {
                if (outbound && id == 0x00) {
                    name = sanitize(new Buf(payload).string());
                } else if (!outbound && id == 0x02) {
                    phase = "play";
                    if (!opened) {
                        opened = true;
                        RecorderState.open(name, server);
                    }
                }
            }
        } catch (Throwable ignored) {
        }
        if (!"play".equals(phase)) {
            return null;
        }
        return new Packet(outbound ? "c" : "s", id, payload);
    }

    private static String sanitize(String s) {
        return s == null || s.isEmpty() ? "player" : s.replaceAll("[^A-Za-z0-9_.-]", "_");
    }

    void close() {
        if (opened) {
            RecorderState.closeSession();
        }
    }

    static final class Packet {
        final String side;
        final int id;
        final byte[] payload;

        Packet(String side, int id, byte[] payload) {
            this.side = side;
            this.id = id;
            this.payload = payload;
        }
    }

    private static final class Buf {
        private final byte[] b;
        private int i;

        Buf(byte[] b) {
            this.b = b;
        }

        int varint() {
            int out = 0, shift = 0;
            while (i < b.length) {
                int x = b[i++] & 0xff;
                out |= (x & 0x7f) << shift;
                if ((x & 0x80) == 0) {
                    return out;
                }
                shift += 7;
            }
            return -1;
        }

        int u16() {
            int out = ((b[i] & 0xff) << 8) | (b[i + 1] & 0xff);
            i += 2;
            return out;
        }

        String string() {
            int n = varint();
            String out = new String(b, i, n, StandardCharsets.UTF_8);
            i += n;
            return out;
        }
    }
}
