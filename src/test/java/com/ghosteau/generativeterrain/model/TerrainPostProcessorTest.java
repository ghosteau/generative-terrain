package com.ghosteau.generativeterrain.model;

import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.SplittableRandom;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TerrainPostProcessorTest
{
    private static final int AIR = 0;
    private static final int STONE = 1;
    private static final int DEEPSLATE = 2;
    private static final int DIAMOND = 3;
    private static final int COAL = 4;

    private static final GroupMapping GROUPS = new GroupMapping(Map.of(
            AIR, "AIR", STONE, "STONE", DEEPSLATE, "DEEPSLATE", DIAMOND, "DIAMOND_ORE", COAL, "COAL_ORE"));

    /** Small grid whose local Y 0 is world Y -4 (so both stone and deepslate fills occur). */
    private static GroupGrid grid(int fill)
    {
        GroupGrid g = new GroupGrid(5, 8, 5, -4);
        g.fill(fill);
        return g;
    }

    @Test
    void removesFloatingSpecks()
    {
        GroupGrid g = grid(AIR);
        g.set(2, 4, 2, STONE);
        TerrainPostProcessor.clean(g, AIR, STONE, DEEPSLATE);
        assertEquals(AIR, g.get(2, 4, 2));
    }

    @Test
    void keepsSolidVoxelsOnTheGridEdge()
    {
        // Edge-replication makes the out-of-bounds neighbour solid too, as in numpy's mode="edge".
        GroupGrid g = grid(AIR);
        g.set(0, 4, 2, STONE);
        TerrainPostProcessor.clean(g, AIR, STONE, DEEPSLATE);
        assertEquals(STONE, g.get(0, 4, 2));
    }

    @Test
    void fillsEnclosedPinholesWithStoneOrDeepslateByDepth()
    {
        GroupGrid g = grid(STONE);
        g.set(2, 2, 2, AIR);   // world Y -2 -> deepslate
        g.set(2, 6, 2, AIR);   // world Y  2 -> stone
        TerrainPostProcessor.clean(g, AIR, STONE, DEEPSLATE);
        assertEquals(DEEPSLATE, g.get(2, 2, 2));
        assertEquals(STONE, g.get(2, 6, 2));
    }

    @Test
    void doesNotFillAirOnTheGridEdge()
    {
        // Parity fix: Java used to count out-of-bounds as solid and fill this voxel; Python never does.
        GroupGrid g = grid(STONE);
        g.set(0, 5, 2, AIR);
        TerrainPostProcessor.clean(g, AIR, STONE, DEEPSLATE);
        assertEquals(AIR, g.get(0, 5, 2));
    }

    @Test
    void leavesMultiVoxelCavesAlone()
    {
        GroupGrid g = grid(STONE);
        g.set(2, 4, 2, AIR);
        g.set(2, 5, 2, AIR);
        TerrainPostProcessor.clean(g, AIR, STONE, DEEPSLATE);
        assertEquals(AIR, g.get(2, 4, 2));
        assertEquals(AIR, g.get(2, 5, 2));
    }

    @Test
    void oresOnlyReplaceStoneWithinTheirDepthBand()
    {
        GroupGrid g = new GroupGrid(16, 384, 16, -64);
        g.fill(STONE);
        for (int x = 0; x < 16; x++)
            for (int z = 0; z < 16; z++)
                for (int y = 300; y < 384; y++) g.set(x, y, z, AIR);   // sky must stay empty

        TerrainPostProcessor.scatterOres(g, GROUPS, STONE, DEEPSLATE, 50.0, new SplittableRandom(1));

        int diamonds = 0;
        int coal = 0;
        for (int x = 0; x < 16; x++)
        {
            for (int y = 0; y < 384; y++)
            {
                for (int z = 0; z < 16; z++)
                {
                    int worldY = y - 64;
                    int v = g.get(x, y, z);
                    if (v == DIAMOND) { diamonds++; assertTrue(worldY >= -64 && worldY <= 16, "diamond at " + worldY); }
                    if (v == COAL) { coal++; assertTrue(worldY >= 0 && worldY <= 256, "coal at " + worldY); }
                    if (y >= 300) assertEquals(AIR, v, "ores must never replace air");
                }
            }
        }
        assertTrue(diamonds > 0 && coal > 0, "with a high density both ores should appear");
    }

    @Test
    void zeroDensityPlacesNoOres()
    {
        GroupGrid g = grid(STONE);
        TerrainPostProcessor.process(g, GROUPS, 0.0, new SplittableRandom(2));
        assertEquals(0, g.count(DIAMOND) + g.count(COAL));
    }

    @Test
    void skipsGracefullyWhenTheVocabularyLacksBasicGroups()
    {
        GroupGrid g = grid(7);
        TerrainPostProcessor.process(g, new GroupMapping(Map.of(7, "SNOW")), 1.0, new SplittableRandom(3));
        assertEquals(g.volume(), g.count(7));
    }
}
