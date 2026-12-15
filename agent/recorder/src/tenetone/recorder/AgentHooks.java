package tenetone.recorder;

import io.netty.channel.ChannelHandler;
import io.netty.channel.ChannelPipeline;

import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;

public final class AgentHooks {
    private static final CopyOnWriteArrayList<ChannelPipeline> PIPELINES = new CopyOnWriteArrayList<ChannelPipeline>();
    private static final Map<ChannelPipeline, PacketTap> TAPS =
            Collections.synchronizedMap(new WeakHashMap<ChannelPipeline, PacketTap>());
    private static final AtomicBoolean STARTED = new AtomicBoolean();
    private static final ThreadLocal<Boolean> SCANNING = new ThreadLocal<Boolean>();

    private AgentHooks() {
    }

    public static void start() {
        if (!STARTED.compareAndSet(false, true)) {
            return;
        }
        Thread scanner = new Thread(new Runnable() {
            public void run() {
                while (true) {
                    scan();
                    try {
                        Thread.sleep(50L);
                    } catch (InterruptedException e) {
                        return;
                    }
                }
            }
        }, "tenetone-recorder-scan");
        scanner.setDaemon(true);
        scanner.start();
    }

    public static void pipelineCreated(ChannelPipeline pipeline) {
        try {
            PIPELINES.add(pipeline);
        } catch (Throwable ignored) {
        }
    }

    public static void pipelineChanged(ChannelPipeline pipeline) {
        if (!Boolean.TRUE.equals(SCANNING.get())) {
            scanOne(pipeline);
        }
    }

    private static void scan() {
        Iterator<ChannelPipeline> it = PIPELINES.iterator();
        while (it.hasNext()) {
            scanOne(it.next());
        }
    }

    private static void scanOne(ChannelPipeline p) {
        if (Boolean.TRUE.equals(SCANNING.get())) {
            return;
        }
        try {
            if (p.channel() == null || !p.channel().isOpen()) {
                PIPELINES.remove(p);
                TAPS.remove(p);
                return;
            }
            SCANNING.set(Boolean.TRUE);
            List<String> names = p.names();
            if (!names.contains("decoder") || !names.contains("encoder")) {
                return;
            }
            if (!names.contains("tenetone.in") || !names.contains("tenetone.out")) {
                PacketTap tap = new PacketTap();
                p.addBefore("decoder", "tenetone.in", tap.inbound());
                p.addBefore("encoder", "tenetone.out", tap.outbound());
                tap.opened(p);
                TAPS.put(p, tap);
                System.out.println("[TenetOneRecorder] tapped " + p.channel() + " handlers=" + names);
                return;
            }
            repositionAfterCodecInsertion(p, names, "decompress", "tenetone.in", "decoder");
            names = p.names();
            repositionAfterCodecInsertion(p, names, "compress", "tenetone.out", "encoder");
        } catch (Throwable ignored) {
        } finally {
            SCANNING.remove();
        }
    }

    // Compression handlers are inserted after the initial taps. Move our byte tap back next to the
    // packet codec so it still sees plaintext packet bodies, not zlib-compressed wire data.
    private static void repositionAfterCodecInsertion(ChannelPipeline p, List<String> names,
                                                      String insertedCodec, String tapName, String anchor) {
        int codec = names.indexOf(insertedCodec);
        if (codec < 0) {
            return;
        }
        int tap = names.indexOf(tapName);
        int base = names.indexOf(anchor);
        if (tap < 0 || base < 0 || (codec < tap && tap < base)) {
            return;
        }
        PacketTap owner = TAPS.get(p);
        if (owner == null) {
            return;
        }
        p.remove(tapName);
        ChannelHandler handler = tapName.equals("tenetone.in") ? owner.inbound() : owner.outbound();
        p.addBefore(anchor, tapName, handler);
    }
}
