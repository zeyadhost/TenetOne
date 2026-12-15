package tenetone.recorder;

import io.netty.buffer.ByteBuf;
import io.netty.channel.ChannelDuplexHandler;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInboundHandlerAdapter;
import io.netty.channel.ChannelOutboundHandlerAdapter;
import io.netty.channel.ChannelPipeline;
import io.netty.channel.ChannelPromise;

import java.util.HashSet;
import java.util.Set;

public final class PacketTap {
    private static final Set<Integer> CLIENT_KEEP = set(0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B);
    private static final Set<Integer> SERVER_KEEP = set(0x01, 0x04, 0x06, 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x0E, 0x0F,
            0x02, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1C, 0x20, 0x22, 0x23,
            0x38, 0x3B, 0x3C, 0x3D, 0x3E, 0x40);

    private final ProtocolState state = new ProtocolState();
    private ChannelPipeline pipeline;

    private static Set<Integer> set(int... ids) {
        Set<Integer> out = new HashSet<Integer>();
        for (int id : ids) {
            out.add(id);
        }
        return out;
    }

    public ChannelInboundHandlerAdapter inbound() {
        return new ChannelInboundHandlerAdapter() {
            public void channelRead(ChannelHandlerContext ctx, Object msg) throws Exception {
                try {
                    if (msg instanceof ByteBuf) {
                        readPacket((ByteBuf) msg, false);
                    }
                } catch (Throwable ignored) {
                }
                ctx.fireChannelRead(msg);
            }

            public void channelInactive(ChannelHandlerContext ctx) throws Exception {
                state.close();
                ctx.fireChannelInactive();
            }
        };
    }

    public ChannelOutboundHandlerAdapter outbound() {
        return new ChannelOutboundHandlerAdapter() {
            public void write(ChannelHandlerContext ctx, Object msg, ChannelPromise promise) throws Exception {
                try {
                    if (msg instanceof ByteBuf) {
                        readPacket((ByteBuf) msg, true);
                    }
                } catch (Throwable ignored) {
                }
                ctx.write(msg, promise);
            }
        };
    }

    public void opened(ChannelPipeline pipeline) {
        this.pipeline = pipeline;
    }

    private void readPacket(ByteBuf wire, boolean outbound) {
        ByteBuf b = wire.duplicate();
        int id = Buffers.varint(b);
        if (id < 0) {
            return;
        }
        byte[] payload = new byte[b.readableBytes()];
        b.readBytes(payload);
        ProtocolState.Packet packet = state.packet(outbound, id, payload);
        if (packet == null || !RecorderState.isRecording()) {
            return;
        }
        if (outbound && CLIENT_KEEP.contains(id) || !outbound && SERVER_KEEP.contains(id)) {
            RecorderState.write(packet);
        }
        if (!outbound && id == 0x40) {
            state.close();
        }
    }

    public void close() {
        try {
            if (pipeline != null) {
                pipeline.remove("tenetone.in");
                pipeline.remove("tenetone.out");
            }
        } catch (Throwable ignored) {
        }
        state.close();
    }
}
