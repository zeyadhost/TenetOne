package tenetone.recorder;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

final class RecorderState {
    private static final Object LOCK = new Object();
    private static final AtomicBoolean RECORDING = new AtomicBoolean(true);
    private static final AtomicLong PACKETS = new AtomicLong();
    private static File dir = new File(System.getProperty("user.home"), "TenetOneRecordings");
    private static BufferedWriter out;
    private static long t0;
    private static String path = "not connected";
    private static String status = "waiting for Minecraft server connection";

    private RecorderState() {
    }

    static void configure(String args) {
        if (args == null || args.trim().isEmpty()) {
            return;
        }
        for (String part : args.split("[;,]")) {
            int eq = part.indexOf('=');
            if (eq <= 0) {
                if (!part.trim().isEmpty()) {
                    dir = new File(part.trim());
                }
                continue;
            }
            String k = part.substring(0, eq).trim().toLowerCase(Locale.ROOT);
            String v = part.substring(eq + 1).trim();
            if (k.equals("dir") || k.equals("out")) {
                dir = new File(v);
            } else if (k.equals("record")) {
                RECORDING.set(Boolean.parseBoolean(v));
            } else if (k.equals("ui")) {
                UiConfig.enabled = Boolean.parseBoolean(v);
            }
        }
    }

    static File outputDir() {
        return dir;
    }

    static void log(String text) {
        String line = "[TenetOneRecorder] " + text;
        System.out.println(line);
        synchronized (LOCK) {
            try {
                dir.mkdirs();
                BufferedWriter log = new BufferedWriter(new FileWriter(new File(dir, "agent.log"), true));
                try {
                    log.write(new SimpleDateFormat("yyyy-MM-dd HH:mm:ss").format(new Date()) + " " + text);
                    log.newLine();
                } finally {
                    log.close();
                }
            } catch (IOException ignored) {
            }
        }
    }

    static boolean isRecording() {
        return RECORDING.get();
    }

    static void setRecording(boolean recording) {
        RECORDING.set(recording);
        mark(recording ? "recording_resume" : "recording_pause");
        status(recording ? "recording" : "paused");
    }

    static void open(String name, String server) {
        synchronized (LOCK) {
            try {
                closeWriter();
                dir.mkdirs();
                String stamp = new SimpleDateFormat("yyyyMMdd-HHmmss").format(new Date());
                File f = new File(dir, name + "-" + stamp + ".jsonl");
                out = new BufferedWriter(new FileWriter(f));
                t0 = System.nanoTime();
                path = f.getAbsolutePath();
                status("recording " + f.getName());
                writeRaw("{\"v\":1,\"name\":" + json(name) + ",\"started\":" + (System.currentTimeMillis() / 1000.0)
                        + ",\"server\":" + json(server) + ",\"source\":\"client-java-agent\",\"protocol\":47}");
            } catch (IOException e) {
                path = "open failed";
                status("open failed: " + e.getMessage());
            }
        }
    }

    static void write(ProtocolState.Packet p) {
        synchronized (LOCK) {
            if (out == null || !RECORDING.get()) {
                return;
            }
            double t = (System.nanoTime() - t0) / 1.0e9;
            StringBuilder b = new StringBuilder(p.payload.length * 2 + 80);
            b.append("{\"t\":").append(String.format(Locale.US, "%.4f", t))
                    .append(",\"d\":\"").append(p.side).append("\",\"id\":").append(p.id)
                    .append(",\"p\":\"");
            for (byte x : p.payload) {
                b.append(Character.forDigit((x >> 4) & 15, 16)).append(Character.forDigit(x & 15, 16));
            }
            b.append("\"}");
            try {
                out.write(b.toString());
                out.newLine();
                if (PACKETS.incrementAndGet() % 64 == 0) {
                    out.flush();
                }
            } catch (IOException e) {
                status("write failed: " + e.getMessage());
            }
        }
    }

    static void mark(String text) {
        synchronized (LOCK) {
            if (out == null) {
                return;
            }
            double t = (System.nanoTime() - t0) / 1.0e9;
            try {
                out.write("{\"t\":" + String.format(Locale.US, "%.4f", t) + ",\"mark\":" + json(text) + "}");
                out.newLine();
                out.flush();
            } catch (IOException ignored) {
            }
        }
    }

    static void closeSession() {
        mark("disconnect");
        synchronized (LOCK) {
            try {
                closeWriter();
            } catch (IOException ignored) {
            }
            status("session closed");
        }
    }

    static void shutdown() {
        synchronized (LOCK) {
            try {
                closeWriter();
            } catch (IOException ignored) {
            }
            status("stopped");
        }
    }

    private static void closeWriter() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }

    private static void writeRaw(String line) throws IOException {
        if (out != null) {
            out.write(line);
            out.newLine();
            out.flush();
        }
    }

    private static String json(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    static String status() {
        synchronized (LOCK) {
            return status;
        }
    }

    static String path() {
        synchronized (LOCK) {
            return path;
        }
    }

    static long packets() {
        return PACKETS.get();
    }

    private static void status(String s) {
        synchronized (LOCK) {
            status = s;
        }
        RecorderWindow.update();
    }
}
