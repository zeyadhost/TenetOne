package tenetone.recorder;

import io.netty.buffer.ByteBuf;

final class Buffers {
    private Buffers() {
    }

    static int varint(ByteBuf b) {
        int out = 0, shift = 0;
        while (b.isReadable()) {
            int x = b.readByte() & 0xff;
            out |= (x & 0x7f) << shift;
            if ((x & 0x80) == 0) {
                return out;
            }
            shift += 7;
            if (shift >= 35) {
                return -1;
            }
        }
        return -1;
    }
}
