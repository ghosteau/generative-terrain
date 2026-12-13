package com.ghosteau.generativeterrain.util;

import io.papermc.paper.registry.RegistryAccess;
import io.papermc.paper.registry.RegistryKey;
import org.bukkit.ChunkSnapshot;
import org.bukkit.Material;
import org.bukkit.NamespacedKey;
import org.bukkit.Registry;
import org.bukkit.block.Biome;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

/**
 * One definition of "a chunk's biome", shared by export, search and generation.
 *
 * <h2>Why this matters</h2>
 * The model is conditioned on a single biome label per chunk. That label must be
 * computed the same way when the training CSV is written and when the plugin asks
 * the model for terrain; otherwise the model is asked about biomes in a dialect
 * it never learned. Previously the exporter used the biome at the surface of the
 * centre column, while search and generation used the biome at Y=64. In
 * mountains Y=64 is underground and can report {@code DRIPSTONE_CAVES}, so the
 * two disagreed. Everything now goes through {@link #chunkLabel}.
 *
 * <h2>Naming</h2>
 * Vanilla biomes use the upper-case key without namespace ({@code FOREST},
 * {@code LUKEWARM_OCEAN}), which is exactly what the existing dataset contains.
 * Datapack biomes keep their namespace ({@code TERRALITH:ALPINE_GROVE}) so
 * custom worlds produce distinct, stable labels for fine-tuning.
 */
public final class Biomes
{
    /** Local X/Z of the column sampled for the chunk label. */
    private static final int CENTER = 8;

    private Biomes() { }

    /**
     * Canonical label for a biome (see class docs for the naming rule).
     *
     * @param biome any biome, vanilla or datapack
     * @return upper-case label, e.g. {@code PLAINS} or {@code TERRALITH:ALPINE_GROVE}
     */
    public static String name(Biome biome)
    {
        try
        {
            NamespacedKey key = biome.getKey();
            String label = NamespacedKey.MINECRAFT.equals(key.getNamespace()) ? key.getKey() : key.toString();
            return label.toUpperCase(Locale.ROOT);
        }
        catch (RuntimeException unkeyed)
        {
            // Legacy Biome.CUSTOM has no key; fall back to the enum-style string the old exporter wrote.
            return biome.toString();
        }
    }

    /**
     * The chunk-level biome label: the biome at the highest non-air block of the
     * chunk's centre column (local x = z = 8).
     *
     * <p>Works on a snapshot, so it is safe to call from any thread. The snapshot
     * must have been taken with biome data included.
     *
     * @param snapshot     chunk snapshot including biomes
     * @param worldMinY    the world's minimum build height (inclusive)
     * @param worldMaxY    the world's maximum build height (exclusive)
     * @return the canonical biome label for the chunk
     */
    public static String chunkLabel(ChunkSnapshot snapshot, int worldMinY, int worldMaxY)
    {
        int top = Math.min(ChunkVolume.MAX_Y, worldMaxY - 1);
        int bottom = Math.max(ChunkVolume.MIN_Y, worldMinY);
        int y = top;
        while (y > bottom && snapshot.getBlockType(CENTER, y, CENTER) == Material.AIR)
        {
            y--;
        }
        return name(snapshot.getBiome(CENTER, y, CENTER));
    }

    /**
     * Resolves player input to a biome label, accepting {@code taiga},
     * {@code TAIGA}, {@code minecraft:taiga} or a datapack key.
     *
     * @param input what the player typed
     * @return the canonical label, or empty if no registered biome matches
     */
    public static Optional<String> resolve(String input)
    {
        String wanted = input.trim();
        for (Biome biome : biomeRegistry())
        {
            String label = name(biome);
            if (label.equalsIgnoreCase(wanted) || biome.getKey().toString().equalsIgnoreCase(wanted))
            {
                return Optional.of(label);
            }
        }
        return Optional.empty();
    }

    /**
     * Every registered biome label, for tab completion.
     *
     * @return labels of all vanilla and datapack biomes
     */
    public static List<String> allLabels()
    {
        List<String> out = new ArrayList<>();
        for (Biome biome : biomeRegistry()) out.add(name(biome));
        return out;
    }

    /** The live biome registry, including datapack biomes. */
    private static Registry<Biome> biomeRegistry()
    {
        return RegistryAccess.registryAccess().getRegistry(RegistryKey.BIOME);
    }
}
