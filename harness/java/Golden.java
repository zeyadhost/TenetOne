import com.mojang.authlib.GameProfile;
import java.io.*;
import java.lang.reflect.Field;
import java.util.*;
import net.minecraft.entity.player.EntityPlayer;
import net.minecraft.entity.player.EntityPlayerMP;
import net.minecraft.init.Blocks;
import net.minecraft.init.Items;
import net.minecraft.item.ItemStack;
import net.minecraft.network.EnumPacketDirection;
import net.minecraft.network.NetHandlerPlayServer;
import net.minecraft.network.NetworkManager;
import net.minecraft.network.Packet;
import net.minecraft.network.play.server.S12PacketEntityVelocity;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.management.ItemInWorldManager;
import net.minecraft.util.BlockPos;
import net.minecraft.world.WorldServer;

/** Replays scripted inputs through the real 1.8.9 server classes and prints JSON traces. */
public class Golden {
    // Default superflat (bedrock, 2 dirt, grass): top solid block at y=3, air above.
    static final int FLOOR = 3;
    static List<int[]> vel = new ArrayList<>();
    static double ox, oz;

    static int f(Object o, String n) throws Exception { Field x = o.getClass().getDeclaredField(n); x.setAccessible(true); return x.getInt(o); }

    static EntityPlayerMP mk(MinecraftServer s, WorldServer w, String name) {
        EntityPlayerMP p = new EntityPlayerMP(s, w, new GameProfile(UUID.nameUUIDFromBytes(name.getBytes()), name), new ItemInWorldManager(w));
        p.playerNetServerHandler = new NetHandlerPlayServer(s, new NetworkManager(EnumPacketDirection.SERVERBOUND) {
            @Override public void sendPacket(Packet pk) {
                if (pk instanceof S12PacketEntityVelocity) try { vel.add(new int[]{f(pk, "motionX"), f(pk, "motionY"), f(pk, "motionZ")}); } catch (Exception e) { throw new RuntimeException(e); }
            }
        }, p);
        return p;
    }

    static void place(EntityPlayerMP p, double x, double y, double z, float yaw) {
        p.setPositionAndRotation(ox + x, FLOOR + 1 + y, oz + z, yaw, 0f);
        p.motionX = p.motionZ = 0; p.motionY = 0; p.onGround = y == 0; p.fallDistance = 0;
    }

    static String st(EntityPlayer p) {
        return String.format(Locale.ROOT, "[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d]", p.posX - ox, p.posY - FLOOR - 1, p.posZ - oz, p.motionX, p.motionY, p.motionZ, p.onGround ? 1 : 0);
    }

    static void run(MinecraftServer s, BufferedReader in, PrintWriter out) throws Exception {
        WorldServer w = s.worldServerForDimension(0);
        BlockPos sp = w.getSpawnPoint();
        ox = sp.getX() + 0.5; oz = sp.getZ() + 0.5;
        EntityPlayerMP a = mk(s, w, "a"), v = mk(s, w, "v");
        a.inventory.mainInventory[0] = new ItemStack(Items.diamond_sword); a.inventory.currentItem = 0;
        v.inventory.mainInventory[0] = new ItemStack(Items.diamond_sword); v.inventory.currentItem = 0;
        place(a, 0, 0, 2, 0); place(v, 0, 0, 0, 0);
        for (int i = 0; i < 70; i++) { a.onUpdate(); v.onUpdate(); a.onUpdateEntity(); v.onUpdateEntity(); }
        String line;
        while ((line = in.readLine()) != null) {
            String[] h = line.trim().split(" ");
            if (h[0].equals("MOVE")) {
                int n = Integer.parseInt(h[2]);
                place(a, 0, 0, 0, 0); a.setSprinting(false); a.setJumping(false);
                for (int i = 0; i < 12; i++) { a.moveForward = a.moveStrafing = 0; a.onLivingUpdate(); }
                StringBuilder sb = new StringBuilder("{\"name\":\"" + h[1] + "\",\"trace\":[");
                boolean spr = false;
                for (int i = 0; i < n; i++) {
                    String[] t = in.readLine().trim().split(" ");
                    float fw = Float.parseFloat(t[0]);
                    spr = fw == 1f && (t[3].equals("1") || spr);
                    a.rotationYaw = Float.parseFloat(t[4]);
                    a.setSprinting(spr);
                    a.moveForward = fw; a.moveStrafing = Float.parseFloat(t[1]);
                    a.setJumping(t[2].equals("1"));
                    a.onLivingUpdate();
                    sb.append(i > 0 ? "," : "").append(st(a));
                }
                out.println(sb.append("]}"));
            } else if (h[0].equals("ATK")) {
                // ATK name dx dz yaw sprint crit armor block gap vair
                double dx = Double.parseDouble(h[2]), dz = Double.parseDouble(h[3]);
                boolean crit = h[6].equals("1");
                int armor = Integer.parseInt(h[7]), gap = Integer.parseInt(h[9]), vair = Integer.parseInt(h[10]);
                v.setHealth(20f); v.hurtResistantTime = 0; v.clearItemInUse();
                v.inventory.mainInventory[0] = new ItemStack(Items.diamond_sword);
                for (int i = 0; i < 4; i++) v.inventory.armorInventory[i] = null;
                if (armor == 20) { v.inventory.armorInventory[3] = new ItemStack(Items.diamond_helmet); v.inventory.armorInventory[2] = new ItemStack(Items.diamond_chestplate); v.inventory.armorInventory[1] = new ItemStack(Items.diamond_leggings); v.inventory.armorInventory[0] = new ItemStack(Items.diamond_boots); }
                place(v, 0, vair > 0 ? 8 : 0, 0, 0);
                for (int i = 0; i < Math.max(vair, 2); i++) v.onUpdateEntity();
                if (vair > 0) { v.setHealth(20f); }
                if (h[8].equals("1")) v.setItemInUse(v.inventory.getCurrentItem(), 72000);
                place(a, dx, crit ? 0.5 : 0, dz, Float.parseFloat(h[4]));
                a.onGround = !crit; a.fallDistance = crit ? 0.3f : 0f;
                StringBuilder sb = new StringBuilder("{\"name\":\"" + h[1] + "\",\"shadow\":" + v.motionY + ",\"blocking\":" + v.isBlocking() + ",\"hits\":[");
                for (int k = 0; k < 2; k++) {
                    // Top up between hits so two crits cannot kill the victim (death drops the sword).
                    v.setHealth(20f);
                    a.onGround = !crit; a.fallDistance = crit ? 0.3f : 0f;
                    a.setSprinting(h[5].equals("1"));
                    vel.clear();
                    float before = v.getHealth();
                    a.attackTargetEntityWithCurrentItem(v);
                    sb.append(k > 0 ? "," : "").append("{\"dmg\":" + (before - v.getHealth()) + ",\"vel\":" + (vel.isEmpty() ? "null" : Arrays.toString(vel.get(0))) + ",\"sprint_after\":" + a.isSprinting() + "}");
                    for (int i = 0; i < gap; i++) v.onUpdate();
                }
                out.println(sb.append("]}"));
            }
        }
        out.flush();
    }

    public static void main(String[] args) throws Exception {
        final String scen = args[0], outp = args[1];
        new Thread(() -> MinecraftServer.main(new String[]{"nogui"})).start();
        MinecraftServer s;
        while ((s = MinecraftServer.getServer()) == null || s.worldServers == null || s.getTickCounter() < 5) Thread.sleep(200);
        final MinecraftServer srv = s;
        srv.addScheduledTask(() -> {
            try (BufferedReader in = new BufferedReader(new FileReader(scen)); PrintWriter out = new PrintWriter(outp)) { run(srv, in, out); }
            catch (Throwable e) { e.printStackTrace(); }
        }).get();
        srv.initiateShutdown();
    }
}
