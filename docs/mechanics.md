# Verified Minecraft Java 1.8.9 mechanics

Every row is ported from decompiled 1.8.9 (MCP stable_22 names). "Golden" means the
simulator output is compared against the real game classes by `tests/test_golden.py`
(traces regenerated with `scripts/golden.sh`). "Source" means read from the code but not
yet covered by a trace.

| Rule | Value | Source method | Status |
|---|---|---|---|
| Walk speed attribute | 0.1 | `EntityPlayer.applyEntityAttributes` | Golden |
| Sprint modifier | x1.3 (operation 2, +0.3) | `EntityLivingBase.setSprinting` | Golden |
| Ground acceleration | speed x 0.16277136 / (0.6 x 0.91)^3 | `EntityLivingBase.moveEntityWithHeading` | Golden |
| Air acceleration | 0.02, sprinting 0.026 | `EntityPlayer.onLivingUpdate` (`jumpMovementFactor`) | Golden |
| Air acceleration follows the sprint flag one tick late | set after the move | `EntityPlayer.onLivingUpdate` | Golden |
| Friction | ground 0.6 x 0.91, air 0.91 | `moveEntityWithHeading` | Golden |
| Gravity, vertical drag | (vy - 0.08) x 0.98 | `moveEntityWithHeading` | Golden |
| Input scaling | x0.98, sneak x0.3, item use x0.2 | `EntityLivingBase.onLivingUpdate`, `MovementInputFromOptions`, `EntityPlayerSP.onLivingUpdate` | Golden (0.98), Source (others) |
| Diagonal input | normalised only when magnitude > 1 | `Entity.moveFlying` | Golden |
| Trig | 65536-entry float sine table | `MathHelper.sin/cos` | Golden |
| Jump | vy = 0.42, sprint jump +0.2 along yaw, 10-tick hold cooldown | `EntityLivingBase.jump`, `onLivingUpdate` | Golden |
| Motion below 0.005 zeroed | per axis | `EntityLivingBase.onLivingUpdate` | Golden |
| Knockback | halve victim motion, 0.4 away from attacker, +0.4 up capped at 0.4 | `EntityLivingBase.knockBack` | Golden |
| Sprint knockback | +0.5 along attacker yaw, +0.1 up; attacker motion x0.6 and sprint cleared | `EntityPlayer.attackTargetEntityWithCurrentItem` | Golden |
| Velocity packet | clamp +-3.9, x8000, truncate | `S12PacketEntityVelocity` | Golden |
| Vertical knockback uses the server-side `motionY` of the victim | falls while the client reports airborne | `EntityPlayerMP`, `knockBack` | Golden |
| Diamond sword damage | 1 + 7 = 8 | `ItemSword` | Golden |
| Critical hit | x1.5 when falling and off ground | `attackTargetEntityWithCurrentItem` | Golden |
| Hurt immunity | `hurtResistantTime` 20; hits while > 10 only apply damage above the last hit, no knockback | `EntityLivingBase.attackEntityFrom` | Golden |
| Sword block | damage (1 + d) / 2, applied before armor | `EntityPlayer.damageEntity` | Golden |
| Armor | d x (25 - armor) / 25 | `EntityLivingBase.applyArmorCalculations` | Golden |
| Attack reach | 3.0 blocks eye to hitbox (hitbox grown 0.1) | `EntityRenderer.getMouseOver` | Source |
| Server reach check | distance squared < 36 | `NetHandlerPlayServer.processUseEntity` | Source |
| Miss delay | 10 ticks after swinging at air | `Minecraft.clickMouse` | Source |
| Double-tap sprint window | 7 ticks | `EntityPlayerSP.onLivingUpdate` | Source |

## Simulator approximations (not yet validated against a live client)

- Opponent rendering delay: both one-way latencies plus `entity_view_delay` ticks, no
  3-tick position interpolation or 1/32-block quantisation.
- Latency is whole ticks, fixed per duel.
- Flat platform only; walls are axis-aligned clamps. No blocks, projectiles, potions,
  hunger, regeneration, enchantments, or armor durability.
- The order in which the server handles the two players' packets within a tick is random.
