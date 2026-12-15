package tenetone.recorder;

import java.lang.instrument.ClassFileTransformer;
import java.lang.instrument.Instrumentation;
import java.security.ProtectionDomain;

import javassist.ClassPool;
import javassist.CtClass;
import javassist.CtConstructor;
import javassist.CtMethod;
import javassist.LoaderClassPath;

public final class RecorderAgent {
    private RecorderAgent() {
    }

    public static void premain(String args, Instrumentation inst) {
        RecorderState.configure(args);
        RecorderWindow.show();
        inst.addTransformer(new PipelineTransformer(), true);
        AgentHooks.start();
        Runtime.getRuntime().addShutdownHook(new Thread(new Runnable() {
            public void run() {
                RecorderState.shutdown();
            }
        }, "tenetone-recorder-close"));
        System.out.println("[TenetOneRecorder] agent installed; output " + RecorderState.outputDir());
    }

    public static void agentmain(String args, Instrumentation inst) {
        premain(args, inst);
    }

    private static final class PipelineTransformer implements ClassFileTransformer {
        public byte[] transform(ClassLoader loader, String className, Class<?> classBeingRedefined,
                                ProtectionDomain domain, byte[] classfileBuffer) {
            if (!"io/netty/channel/DefaultChannelPipeline".equals(className)) {
                return null;
            }
            try {
                ClassPool pool = new ClassPool(true);
                if (loader != null) {
                    pool.insertClassPath(new LoaderClassPath(loader));
                }
                CtClass cls = pool.get("io.netty.channel.DefaultChannelPipeline");
                for (CtConstructor ctor : cls.getDeclaredConstructors()) {
                    ctor.insertAfter("tenetone.recorder.AgentHooks.pipelineCreated($0);");
                }
                for (CtMethod method : cls.getDeclaredMethods()) {
                    String name = method.getName();
                    if (name.equals("addBefore") || name.equals("addAfter")) {
                        method.insertAfter("tenetone.recorder.AgentHooks.pipelineChanged($0);");
                    }
                }
                byte[] out = cls.toBytecode();
                cls.detach();
                System.out.println("[TenetOneRecorder] hooked Netty channel pipelines");
                return out;
            } catch (Throwable t) {
                System.err.println("[TenetOneRecorder] Netty hook failed: " + t);
                return null;
            }
        }
    }
}
