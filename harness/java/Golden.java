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
import net.minecraft.network.play.client.C08PacketPlayerBlockPlacement;
import net.minecraft.network.play.server.S12PacketEntityVelocity;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.management.ItemInWorldManager;
import net.minecraft.util.BlockPos;
import net.minecraft.util.MovingObjectPosition;
import net.minecraft.util.Vec3;
import net.minecraft.world.WorldServer;

/** Replays scripted inputs through the real 1.8.9 server classes and prints JSON traces. */
public class Golden {
    // Default superflat (bedrock, 2 dirt, grass): top solid block at y=3, air above.
    static final int FLOOR = 3;
    static List<int[]> vel = new ArrayList<>();
    static EntityPlayerMP builder;
    static double ox, oz, oy = FLOOR + 1;
    // Block scenarios are built in the air so nothing but their own blocks can be touched.
    static final int BLOCK_BASE = FLOOR + 1 + 30;

    static final Field HAS_MOVED;
    static {
        try { HAS_MOVED = NetHandlerPlayServer.class.getDeclaredField("hasMoved"); HAS_MOVED.setAccessible(true); }
        catch (NoSuchFieldException e) { throw new ExceptionInInitializerError(e); }
    }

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
        p.setPositionAndRotation(ox + x, oy + y, oz + z, yaw, 0f);
        p.motionX = p.motionZ = 0; p.motionY = 0; p.onGround = y == 0; p.fallDistance = 0;
    }

    static String st(EntityPlayer p) {
        return String.format(Locale.ROOT, "[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d]", p.posX - ox, p.posY - oy, p.posZ - oz, p.motionX, p.motionY, p.motionZ, p.onGround ? 1 : 0);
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
            } else if (h[0].equals("BMOVE")) {
                // BMOVE name ticks blocks startX startY startZ; block lines "x y z"; tick lines "fwd strafe jump sprint yaw sneak"
                int n = Integer.parseInt(h[2]), nb = Integer.parseInt(h[3]);
                double pox = ox, poz = oz;
                ox = sp.getX(); oz = sp.getZ(); oy = BLOCK_BASE;
                List<BlockPos> blocks = new ArrayList<>();
                for (int i = 0; i < nb; i++) {
                    String[] t = in.readLine().trim().split(" ");
                    BlockPos bp = new BlockPos(sp.getX() + Integer.parseInt(t[0]), BLOCK_BASE + Integer.parseInt(t[1]), sp.getZ() + Integer.parseInt(t[2]));
                    w.setBlockState(bp, Blocks.stone.getDefaultState());
                    blocks.add(bp);
                }
                place(a, Double.parseDouble(h[4]), Double.parseDouble(h[5]), Double.parseDouble(h[6]), 0); a.setSprinting(false); a.setJumping(false); a.setSneaking(false);
                for (int i = 0; i < 12; i++) { a.moveForward = a.moveStrafing = 0; a.onLivingUpdate(); }
                StringBuilder sb = new StringBuilder("{\"name\":\"" + h[1] + "\",\"trace\":[");
                boolean spr = false;
                for (int i = 0; i < n; i++) {
                    String[] t = in.readLine().trim().split(" ");
                    boolean sneak = t[5].equals("1");
                    // MovementInputFromOptions scales both axes while sneaking.
                    float fw = Float.parseFloat(t[0]), st = Float.parseFloat(t[1]);
                    if (sneak) { fw = (float)((double)fw * 0.3D); st = (float)((double)st * 0.3D); }
                    // EntityPlayerSP.onLivingUpdate: sprint needs forward >= 0.8 and ends on a horizontal collision.
                    spr = fw >= 0.8f && !a.isCollidedHorizontally && (t[3].equals("1") || spr);
                    a.rotationYaw = Float.parseFloat(t[4]);
                    a.setSneaking(sneak);
                    a.setSprinting(spr);
                    a.moveForward = fw; a.moveStrafing = st;
                    a.setJumping(t[2].equals("1"));
                    a.onLivingUpdate();
                    sb.append(i > 0 ? "," : "").append(st(a));
                }
                out.println(sb.append("]}"));
                for (BlockPos bp : blocks) w.setBlockToAir(bp);
                a.setSneaking(false);
                ox = pox; oz = poz; oy = FLOOR + 1;
            } else if (h[0].equals("PLACE")) {
                // PLACE name blocks x y z yaw pitch sneak; block lines "x y z". One right click with a block in hand.
                int nb = Integer.parseInt(h[2]);
                double pox = ox, poz = oz;
                ox = sp.getX(); oz = sp.getZ(); oy = BLOCK_BASE;
                List<BlockPos> blocks = new ArrayList<>();
                for (int i = 0; i < nb; i++) {
                    String[] t = in.readLine().trim().split(" ");
                    BlockPos bp = new BlockPos(sp.getX() + Integer.parseInt(t[0]), BLOCK_BASE + Integer.parseInt(t[1]), sp.getZ() + Integer.parseInt(t[2]));
                    w.setBlockState(bp, Blocks.stone.getDefaultState());
                    blocks.add(bp);
                }
                // The placer must be a world entity so the server sees its body blocking the placement.
                if (builder == null) { builder = mk(s, w, "c"); place(builder, 0.5, 0, 0.5, 0); w.spawnEntityInWorld(builder); }
                EntityPlayerMP c = builder;
                c.setSneaking(h[8].equals("1"));
                place(c, Double.parseDouble(h[3]), Double.parseDouble(h[4]), Double.parseDouble(h[5]), Float.parseFloat(h[6]));
                c.rotationPitch = Float.parseFloat(h[7]);
                // EntityLivingBase.getLook reads the head yaw, which a real client keeps equal to its view yaw.
                c.rotationYawHead = c.rotationYaw;
                w.updateEntityWithOptionalForce(c, false);
                Vec3 eye = new Vec3(c.posX, c.posY + c.getEyeHeight(), c.posZ), look = c.getLookVec();
                MovingObjectPosition mop = w.rayTraceBlocks(eye, eye.addVector(look.xCoord * 4.5, look.yCoord * 4.5, look.zCoord * 4.5), false, false, true);
                String res = "{\"name\":\"" + h[1] + "\",\"hit\":false,\"placed\":null}";
                if (mop != null && mop.typeOfHit == MovingObjectPosition.MovingObjectType.BLOCK) {
                    BlockPos bp = mop.getBlockPos(), tgt = bp.offset(mop.sideHit);
                    boolean was = w.getBlockState(tgt).getBlock() == Blocks.stone;
                    ItemStack stack = new ItemStack(Blocks.stone, 64);
                    c.inventory.mainInventory[0] = stack; c.inventory.currentItem = 0;
                    // Same packet and handler a vanilla client's right click reaches, including the server's own checks.
                    HAS_MOVED.setBoolean(c.playerNetServerHandler, true);
                    c.playerNetServerHandler.processPlayerBlockPlacement(new C08PacketPlayerBlockPlacement(bp, mop.sideHit.getIndex(), stack,
                        (float)(mop.hitVec.xCoord - bp.getX()), (float)(mop.hitVec.yCoord - bp.getY()), (float)(mop.hitVec.zCoord - bp.getZ())));
                    boolean now = !was && w.getBlockState(tgt).getBlock() == Blocks.stone;
                    if (now) blocks.add(tgt);
                    res = String.format(Locale.ROOT, "{\"name\":\"%s\",\"hit\":true,\"cell\":[%d,%d,%d],\"side\":%d,\"placed\":%s}", h[1],
                        bp.getX() - sp.getX(), bp.getY() - BLOCK_BASE, bp.getZ() - sp.getZ(), mop.sideHit.getIndex(),
                        now ? String.format("[%d,%d,%d]", tgt.getX() - sp.getX(), tgt.getY() - BLOCK_BASE, tgt.getZ() - sp.getZ()) : "null");
                }
                out.println(res);
                for (BlockPos bp : blocks) w.setBlockToAir(bp);
                c.setSneaking(false);
                // Park the builder far above so it cannot push the players used by other scenarios.
                c.setPosition(c.posX, 200, c.posZ); w.updateEntityWithOptionalForce(c, false);
                ox = pox; oz = poz; oy = FLOOR + 1;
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
