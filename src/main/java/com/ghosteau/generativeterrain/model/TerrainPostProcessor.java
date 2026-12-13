package com.ghosteau.generativeterrain.model;

import java.util.ArrayList;
import java.util.List;
import java.util.OptionalInt;
import java.util.random.RandomGenerator;

/**
 * Deterministic clean-up of a generated {@link GroupGrid}, mirroring the Python
 * {@code gt_terrain.postprocess} module so in-game terrain matches the notebook.
 *
 * <ol>
 *   <li><b>Despeckle</b>: remove solid voxels with no solid face-neighbour
 *       (floating single blocks).</li>
 *   <li><b>Fill pinholes</b>: turn air voxels whose six face-neighbours are all
 *       solid into stone (deepslate below Y=0).</li>
 *   <li><b>Scatter ores</b>: sprinkle ore groups into stone/deepslate by depth
 *       band and rarity. Learning rare, scattered classes from a VAE is
 *       unreliable; placing them procedurally is controllable and always works,
 *       which is also how vanilla Minecraft does it.</li>
 * </ol>
 *
 * <h2>Parity with Python</h2>
 * <ul>
 *   <li><b>Grid edges.</b> Python pads with {@code np.pad(mode="edge")}, so an
 *       out-of-bounds neighbour has the same value as the voxel itself. Earlier
 *       Java code always treated out-of-bounds as solid, which could fill air
 *       voxels on the chunk border that Python leaves alone. Fixed here.</li>
 *   <li><b>Ore odds.</b> Python draws an independent field per ore in table order
 *       and removes placed voxels from eligibility. Drawing per voxel in the same
 *       order and stopping at the first hit gives exactly the same per-voxel
 *       probabilities. Ores missing from the model's vocabulary are skipped
 *       without consuming a draw, as in Python.</li>
 * </ul>
 */
public final class TerrainPostProcessor
{
    /**
     * One row of the ore table.
     *
     * @param group       ore group name, as in {@code block_group_mapping.json}
     * @param minWorldY   lowest world Y the ore may appear at (inclusive)
     * @param maxWorldY   highest world Y the ore may appear at (inclusive)
     * @param probability per-eligible-voxel spawn chance before the density multiplier
     */
    public record OreRule(String group, int minWorldY, int maxWorldY, double probability) { }

    /** Ore table; must stay identical to {@code ORE_SCATTER} in {@code postprocess.py}. */
    public static final List<OreRule> ORE_SCATTER = List.of(
            new OreRule("COAL_ORE",       0, 256, 0.012),
            new OreRule("IRON_ORE",     -64, 256, 0.009),
            new OreRule("COPPER_ORE",   -16, 112, 0.007),
            new OreRule("REDSTONE_ORE", -64,  15, 0.008),
            new OreRule("GOLD_ORE",     -64,  32, 0.0030),
            new OreRule("LAPIS_ORE",    -64,  64, 0.0025),
            new OreRule("DIAMOND_ORE",  -64,  16, 0.0018),
            new OreRule("EMERALD_ORE",  -16, 256, 0.0010));

    private TerrainPostProcessor() { }

    /**
     * Runs the full pipeline in place: despeckle, fill pinholes, scatter ores.
     * Does nothing if the vocabulary lacks {@code AIR}, {@code STONE} or
     * {@code DEEPSLATE} (a model trained on some other block set).
     *
     * @param grid       the grid to modify
     * @param groups     the model's group vocabulary
     * @param oreDensity multiplier on every ore probability (0 disables ores)
     * @param rng        randomness for ore placement
     */
    public static void process(GroupGrid grid, GroupMapping groups, double oreDensity, RandomGenerator rng)
    {
        OptionalInt air = groups.id("AIR");
        OptionalInt stone = groups.id("STONE");
        OptionalInt deepslate = groups.id("DEEPSLATE");
        if (air.isEmpty() || stone.isEmpty() || deepslate.isEmpty()) return;

        clean(grid, air.getAsInt(), stone.getAsInt(), deepslate.getAsInt());
        if (oreDensity > 0)
        {
            scatterOres(grid, groups, stone.getAsInt(), deepslate.getAsInt(), oreDensity, rng);
        }
    }

    /**
     * Despeckle then fill single-voxel pinholes, in place. Only single-voxel
     * anomalies change, so real multi-voxel caves and overhangs survive.
     *
     * @param grid      the grid to modify
     * @param air       id of the AIR group
     * @param stone     id of the STONE group (fill above Y=0)
     * @param deepslate id of the DEEPSLATE group (fill below Y=0)
     */
    public static void clean(GroupGrid grid, int air, int stone, int deepslate)
    {
        int[] cells = grid.cells();

        // Pass 1: floating specks -> air.
        boolean[] solid = solidMask(cells, air);
        forEachCell(grid, (x, y, z, i) ->
        {
            if (solid[i] && solidNeighbours(grid, solid, x, y, z, i) == 0) cells[i] = air;
        });

        // Pass 2: enclosed pinholes -> stone/deepslate (mask recomputed after pass 1).
        boolean[] solid2 = solidMask(cells, air);
        forEachCell(grid, (x, y, z, i) ->
        {
            if (!solid2[i] && solidNeighbours(grid, solid2, x, y, z, i) == 6)
            {
                cells[i] = (y + grid.minY() < 0) ? deepslate : stone;
            }
        });
    }

    /**
     * Scatters ores into stone and deepslate, in place.
     *
     * @param grid      the grid to modify
     * @param groups    vocabulary used to look up ore group ids
     * @param stone     id of the STONE group
     * @param deepslate id of the DEEPSLATE group
     * @param density   multiplier on every ore probability
     * @param rng       randomness source
     */
    public static void scatterOres(GroupGrid grid, GroupMapping groups, int stone, int deepslate,
                                   double density, RandomGenerator rng)
    {
        // Resolve the table once into primitive arrays; ores the model doesn't know are dropped.
        List<OreRule> usable = new ArrayList<>();
        List<Integer> usableIds = new ArrayList<>();
        for (OreRule rule : ORE_SCATTER)
        {
            OptionalInt id = groups.id(rule.group());
            if (id.isEmpty()) continue;
            usable.add(rule);
            usableIds.add(id.getAsInt());
        }
        int n = usable.size();
        if (n == 0) return;
        int[] oreId = new int[n];
        int[] minY = new int[n];
        int[] maxY = new int[n];
        double[] odds = new double[n];
        for (int k = 0; k < n; k++)
        {
            oreId[k] = usableIds.get(k);
            minY[k] = usable.get(k).minWorldY();
            maxY[k] = usable.get(k).maxWorldY();
            odds[k] = usable.get(k).probability() * density;
        }

        int[] cells = grid.cells();
        forEachCell(grid, (x, y, z, i) ->
        {
            int g = cells[i];
            if (g != stone && g != deepslate) return;
            int worldY = y + grid.minY();
            for (int k = 0; k < n; k++)
            {
                if (worldY < minY[k] || worldY > maxY[k]) continue;
                if (rng.nextDouble() < odds[k])
                {
                    cells[i] = oreId[k];
                    return;   // one ore per voxel; earlier table rows win
                }
            }
        });
    }

    // ---------------------------------------------------------------- helpers

    /** Visitor over every cell with its coordinates and flat index. */
    @FunctionalInterface
    private interface CellVisitor
    {
        void visit(int x, int localY, int z, int index);
    }

    private static void forEachCell(GroupGrid grid, CellVisitor visitor)
    {
        int i = 0;
        for (int x = 0; x < grid.sizeX(); x++)
            for (int y = 0; y < grid.sizeY(); y++)
                for (int z = 0; z < grid.sizeZ(); z++)
                    visitor.visit(x, y, z, i++);
    }

    private static boolean[] solidMask(int[] cells, int air)
    {
        boolean[] solid = new boolean[cells.length];
        for (int i = 0; i < cells.length; i++) solid[i] = cells[i] != air;
        return solid;
    }

    /**
     * Number of solid face-neighbours, edge-replicated: a neighbour outside the
     * grid counts as the voxel itself (Python's {@code np.pad(mode="edge")}).
     */
    private static int solidNeighbours(GroupGrid g, boolean[] solid, int x, int y, int z, int i)
    {
        boolean self = solid[i];
        int strideX = g.sizeY() * g.sizeZ();
        int strideY = g.sizeZ();
        int n = 0;
        n += (x > 0)              ? (solid[i - strideX] ? 1 : 0) : (self ? 1 : 0);
        n += (x < g.sizeX() - 1)  ? (solid[i + strideX] ? 1 : 0) : (self ? 1 : 0);
        n += (y > 0)              ? (solid[i - strideY] ? 1 : 0) : (self ? 1 : 0);
        n += (y < g.sizeY() - 1)  ? (solid[i + strideY] ? 1 : 0) : (self ? 1 : 0);
        n += (z > 0)              ? (solid[i - 1] ? 1 : 0)       : (self ? 1 : 0);
        n += (z < g.sizeZ() - 1)  ? (solid[i + 1] ? 1 : 0)       : (self ? 1 : 0);
        return n;
    }
}
