package com.ghosteau.generativeterrain.model;

import org.bukkit.Material;
import org.bukkit.block.data.BlockData;
import org.bukkit.block.data.type.Leaves;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Turns a grid of block <i>groups</i> into concrete blocks.
 *
 * <p>The model predicts 27 coarse groups ({@code OAK_WOOD}, {@code IRON_ORE},
 * ...) because that is learnable from a few thousand chunks. Picking the exact
 * block is a deterministic decision made from the generated grid itself:
 * <ul>
 *   <li><b>Ores</b>: deepslate variant below Y=0, stone variant above.</li>
 *   <li><b>Wood</b>: a log if it sits on a trunk that reaches the ground and has
 *       more wood above it; otherwise leaves. Leaves are placed
 *       <i>persistent</i>, so they don't decay when the generated tree has no
 *       log within vanilla's 6-block range.</li>
 *   <li><b>Vegetation</b>: seagrass under water on solid ground, short grass on
 *       grass/dirt, otherwise nothing.</li>
 * </ul>
 *
 * <h2>What this replaced</h2>
 * The old code decided log vs leaves by scanning the <i>world</i> in a 5x5x5 box
 * around each voxel: about 12 million block reads per chunk. It also passed
 * chunk-local x/z as world coordinates, so it was reading blocks near world
 * origin (0, 0) rather than the chunk being generated. Reading only the grid
 * fixes both and is effectively free.
 *
 * <p>Unknown group names (for example from a fine-tuned model with an extra
 * group) are matched to a {@link Material} of the same name when one exists,
 * which makes custom vocabularies work without plugin changes. Anything else
 * becomes stone and is reported by {@link #unmappedGroups()}.
 *
 * <p>Construct on the main thread (block data creation touches registries);
 * {@link #expand} is pure and safe to call from any thread.
 */
public final class BlockPalette
{
    private enum Kind { FIXED, ORE, WOOD, VEGETATION }

    private static final Map<String, Material> FIXED = Map.ofEntries(
            Map.entry("AIR", Material.AIR),
            Map.entry("CAVE_AIR", Material.AIR),
            Map.entry("STONE", Material.STONE),
            Map.entry("DEEPSLATE", Material.DEEPSLATE),
            Map.entry("DIRT", Material.DIRT),
            Map.entry("GRASS", Material.GRASS_BLOCK),
            Map.entry("SAND", Material.SAND),
            Map.entry("GRAVEL", Material.GRAVEL),
            Map.entry("CLAY", Material.CLAY),
            Map.entry("WATER", Material.WATER),
            Map.entry("LAVA", Material.LAVA),
            Map.entry("BEDROCK", Material.BEDROCK),
            // Glow lichen, moss, sculk, dripstone: cave decoration the model can't place well.
            Map.entry("MISC", Material.STONE));

    /** Ore group -> {stone variant, deepslate variant}. */
    private static final Map<String, Material[]> ORES = Map.of(
            "COAL_ORE",     new Material[]{Material.COAL_ORE, Material.DEEPSLATE_COAL_ORE},
            "IRON_ORE",     new Material[]{Material.IRON_ORE, Material.DEEPSLATE_IRON_ORE},
            "COPPER_ORE",   new Material[]{Material.COPPER_ORE, Material.DEEPSLATE_COPPER_ORE},
            "GOLD_ORE",     new Material[]{Material.GOLD_ORE, Material.DEEPSLATE_GOLD_ORE},
            "REDSTONE_ORE", new Material[]{Material.REDSTONE_ORE, Material.DEEPSLATE_REDSTONE_ORE},
            "LAPIS_ORE",    new Material[]{Material.LAPIS_ORE, Material.DEEPSLATE_LAPIS_ORE},
            "DIAMOND_ORE",  new Material[]{Material.DIAMOND_ORE, Material.DEEPSLATE_DIAMOND_ORE},
            "EMERALD_ORE",  new Material[]{Material.EMERALD_ORE, Material.DEEPSLATE_EMERALD_ORE});

    /** Wood group -> {log, leaves}. */
    private static final Map<String, Material[]> WOODS = Map.of(
            "OAK_WOOD",      new Material[]{Material.OAK_LOG, Material.OAK_LEAVES},
            "SPRUCE_WOOD",   new Material[]{Material.SPRUCE_LOG, Material.SPRUCE_LEAVES},
            "BIRCH_WOOD",    new Material[]{Material.BIRCH_LOG, Material.BIRCH_LEAVES},
            "JUNGLE_WOOD",   new Material[]{Material.JUNGLE_LOG, Material.JUNGLE_LEAVES},
            "ACACIA_WOOD",   new Material[]{Material.ACACIA_LOG, Material.ACACIA_LEAVES},
            "DARK_OAK_WOOD", new Material[]{Material.DARK_OAK_LOG, Material.DARK_OAK_LEAVES});

    private final Kind[] kind;
    private final BlockData[] primary;     // FIXED: the block; ORE: stone variant; WOOD: log
    private final BlockData[] secondary;   // ORE: deepslate variant; WOOD: leaves
    private final boolean[] wood;
    private final boolean[] ground;        // solid terrain that can hold a trunk or seagrass
    private final boolean[] soil;          // grass or dirt (can hold short grass)
    private final boolean[] water;
    private final BlockData air;
    private final BlockData waterBlock;
    private final BlockData shortGrass;
    private final BlockData seagrass;
    private final List<String> unmapped = new ArrayList<>();

    /**
     * Resolves every group of the model's vocabulary to block data up front.
     *
     * @param groups the model's group vocabulary
     */
    public BlockPalette(GroupMapping groups)
    {
        int n = groups.size();
        kind = new Kind[n];
        primary = new BlockData[n];
        secondary = new BlockData[n];
        wood = new boolean[n];
        ground = new boolean[n];
        soil = new boolean[n];
        water = new boolean[n];

        air = Material.AIR.createBlockData();
        waterBlock = Material.WATER.createBlockData();
        shortGrass = Material.SHORT_GRASS.createBlockData();
        seagrass = Material.SEAGRASS.createBlockData();

        for (int id = 0; id < n; id++)
        {
            String name = groups.name(id);
            if (name == null) continue;   // gap in the id space: expands to air

            if (WOODS.containsKey(name))
            {
                Material[] m = WOODS.get(name);
                kind[id] = Kind.WOOD;
                primary[id] = m[0].createBlockData();
                secondary[id] = persistentLeaves(m[1]);
                wood[id] = true;
            }
            else if (ORES.containsKey(name))
            {
                Material[] m = ORES.get(name);
                kind[id] = Kind.ORE;
                primary[id] = m[0].createBlockData();
                secondary[id] = m[1].createBlockData();
                ground[id] = true;
            }
            else if (name.equals("VEGETATION"))
            {
                kind[id] = Kind.VEGETATION;
            }
            else
            {
                Material m = FIXED.get(name);
                if (m == null)
                {
                    Material direct = Material.matchMaterial(name);
                    if (direct != null && direct.isBlock())
                    {
                        m = direct;
                    }
                    else
                    {
                        m = Material.STONE;
                        unmapped.add(name);
                    }
                }
                kind[id] = Kind.FIXED;
                primary[id] = m.createBlockData();
                ground[id] = m.isSolid();
                soil[id] = name.equals("GRASS") || name.equals("DIRT");
                water[id] = m == Material.WATER;
            }
        }
    }

    /**
     * Group names this palette could not resolve and is rendering as stone.
     *
     * @return unmodifiable list, empty when every group is understood
     */
    public List<String> unmappedGroups()
    {
        return Collections.unmodifiableList(unmapped);
    }

    /**
     * Chooses a concrete block for every cell.
     *
     * <p>The result uses the grid's flat indexing ({@link GroupGrid#index}).
     * Entries are shared, immutable-by-convention instances: do not modify them.
     *
     * @param grid the post-processed group grid
     * @return one block data per cell
     */
    public BlockData[] expand(GroupGrid grid)
    {
        int[] cells = grid.cells();
        BlockData[] out = new BlockData[cells.length];
        int sizeY = grid.sizeY();
        int strideY = grid.sizeZ();   // distance between (x, y, z) and (x, y+1, z)

        for (int x = 0; x < grid.sizeX(); x++)
        {
            for (int z = 0; z < grid.sizeZ(); z++)
            {
                // Walk each column bottom-up, carrying "the voxel below is a supported trunk".
                boolean trunkBelow = false;
                for (int y = 0; y < sizeY; y++)
                {
                    int i = grid.index(x, y, z);
                    int g = cells[i];
                    int below = (y > 0) ? cells[i - strideY] : -1;
                    int above = (y < sizeY - 1) ? cells[i + strideY] : -1;

                    boolean supported = is(wood, g) && y > 0 && (is(ground, below) || trunkBelow);
                    out[i] = choose(g, y + grid.minY(), below, above, supported);
                    trunkBelow = supported;
                }
            }
        }
        return out;
    }

    private BlockData choose(int g, int worldY, int below, int above, boolean supportedWood)
    {
        if (g < 0 || g >= kind.length || kind[g] == null) return air;
        return switch (kind[g])
        {
            case FIXED -> primary[g];
            case ORE -> worldY < 0 ? secondary[g] : primary[g];
            case WOOD -> (supportedWood && is(wood, above)) ? primary[g] : secondary[g];
            case VEGETATION -> is(water, above)
                    ? (is(ground, below) ? seagrass : waterBlock)
                    : (is(soil, below) ? shortGrass : air);
        };
    }

    private static boolean is(boolean[] table, int id)
    {
        return id >= 0 && id < table.length && table[id];
    }

    private static BlockData persistentLeaves(Material leaves)
    {
        BlockData data = leaves.createBlockData();
        if (data instanceof Leaves l) l.setPersistent(true);
        return data;
    }
}
