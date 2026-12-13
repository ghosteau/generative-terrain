package com.ghosteau.generativeterrain.export;

import com.ghosteau.generativeterrain.util.Biomes;
import com.ghosteau.generativeterrain.util.ChunkVolume;
import org.bukkit.Chunk;
import org.bukkit.ChunkSnapshot;
import org.bukkit.Material;
import org.bukkit.block.Biome;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.HashMap;
import java.util.Map;

/**
 * Writes one chunk as a training CSV: one row per voxel, 16 x 384 x 16 = 98,304 rows.
 *
 * <h2>Schema (unchanged; the Hugging Face dataset uses it)</h2>
 * <pre>{@value #CSV_HEADER}</pre>
 * The training pipeline reads only {@code x, y, z, ChunkBiome, Block_ID}. The
 * neighbour, light and surface columns are kept for analysis but are never model
 * inputs: they describe the terrain being generated, so using them would leak
 * the answer (see the project README).
 *
 * <h2>How it runs</h2>
 * Work is split by thread:
 * <ol>
 *   <li>{@link #capture} (main thread, about a millisecond) copies the chunk and
 *       its four neighbours into immutable {@link ChunkSnapshot}s. Neighbours are
 *       needed because the edge voxels' left/right/front/behind columns live in
 *       the next chunk over.</li>
 *   <li>{@link #write} (any thread) streams rows straight to disk through a
 *       buffered UTF-8 writer, into a {@code .part} file that is atomically
 *       renamed when complete. A crash never leaves a half-written {@code .csv}
 *       for the training glob to pick up.</li>
 * </ol>
 * Previously the whole ~7 MB CSV was built as one string on the main thread
 * (about 700k block lookups each time), which could stall the server for a
 * noticeable fraction of a second per chunk.
 *
 * <h2>One subtle difference</h2>
 * {@code Light_Level} is {@code max(sky light, block light)}: the value at noon.
 * The old exporter used live brightness, which also depended on the time of
 * day when the command ran. The column is analysis-only.
 */
public final class ChunkCsvWriter
{
    /** The CSV header row; column order is part of the dataset contract. */
    public static final String CSV_HEADER =
            "x,y,z,ChunkBiome,Biome,Block_ID,Is_Surface,Light_Level,"
            + "Block_to_Left,Block_to_Right,Block_Below,Block_Above,Block_in_Front,Block_Behind";

    private ChunkCsvWriter() { }

    /**
     * Immutable copy of everything needed to write one chunk.
     *
     * @param chunkX    chunk X
     * @param chunkZ    chunk Z
     * @param worldMinY the world's minimum build height (inclusive)
     * @param worldMaxY the world's maximum build height (exclusive)
     * @param centre    the chunk itself, with biome data
     * @param west      neighbour at X-1 (the "left" column for x = 0)
     * @param east      neighbour at X+1 (the "right" column for x = 15)
     * @param north     neighbour at Z-1 (the "front" column for z = 0)
     * @param south     neighbour at Z+1 (the "behind" column for z = 15)
     */
    public record Capture(int chunkX, int chunkZ, int worldMinY, int worldMaxY,
                          ChunkSnapshot centre, ChunkSnapshot west, ChunkSnapshot east,
                          ChunkSnapshot north, ChunkSnapshot south) { }

    /**
     * Snapshots a chunk and its four neighbours. Main thread only; all five
     * chunks must be loaded.
     *
     * @param centre the chunk to export
     * @param west   chunk at X-1
     * @param east   chunk at X+1
     * @param north  chunk at Z-1
     * @param south  chunk at Z+1
     * @return a thread-safe capture for {@link #write}
     */
    public static Capture capture(Chunk centre, Chunk west, Chunk east, Chunk north, Chunk south)
    {
        return capture(centre.getChunkSnapshot(false, true, false), centre.getX(), centre.getZ(),
                centre.getWorld().getMinHeight(), centre.getWorld().getMaxHeight(), west, east, north, south);
    }

    /**
     * Variant for callers that already hold the centre snapshot (taken with biomes).
     *
     * @param centre    snapshot of the chunk to export, including biomes
     * @param chunkX    chunk X
     * @param chunkZ    chunk Z
     * @param worldMinY world minimum build height (inclusive)
     * @param worldMaxY world maximum build height (exclusive)
     * @param west      chunk at X-1
     * @param east      chunk at X+1
     * @param north     chunk at Z-1
     * @param south     chunk at Z+1
     * @return a thread-safe capture for {@link #write}
     */
    public static Capture capture(ChunkSnapshot centre, int chunkX, int chunkZ, int worldMinY, int worldMaxY,
                                  Chunk west, Chunk east, Chunk north, Chunk south)
    {
        return new Capture(chunkX, chunkZ, worldMinY, worldMaxY, centre,
                blocksOnly(west), blocksOnly(east), blocksOnly(north), blocksOnly(south));
    }

    /**
     * Streams the CSV for a capture to {@code file}, creating parent folders.
     * Safe to call from any thread.
     *
     * @param file destination ({@code .csv}); replaced if it exists
     * @param c    the captured chunk
     * @throws IOException if the file cannot be written
     */
    public static void write(Path file, Capture c) throws IOException
    {
        Path parent = file.getParent();
        if (parent != null) Files.createDirectories(parent);
        Path part = file.resolveSibling(file.getFileName() + ".part");

        String chunkBiome = Biomes.chunkLabel(c.centre(), c.worldMinY(), c.worldMaxY());
        Map<Biome, String> biomeNames = new HashMap<>();

        try (BufferedWriter w = Files.newBufferedWriter(part, StandardCharsets.UTF_8))
        {
            w.write(CSV_HEADER);
            w.write('\n');
            StringBuilder row = new StringBuilder(192);
            for (int x = 0; x < ChunkVolume.SIZE_X; x++)
            {
                for (int y = ChunkVolume.MIN_Y; y <= ChunkVolume.MAX_Y; y++)
                {
                    boolean inWorld = y >= c.worldMinY() && y < c.worldMaxY();
                    for (int z = 0; z < ChunkVolume.SIZE_Z; z++)
                    {
                        Material above = typeAt(c, x, y + 1, z);
                        String biome = inWorld
                                ? biomeNames.computeIfAbsent(c.centre().getBiome(x, y, z), Biomes::name)
                                : chunkBiome;
                        int light = inWorld
                                ? Math.max(c.centre().getBlockSkyLight(x, y, z), c.centre().getBlockEmittedLight(x, y, z))
                                : 0;

                        row.setLength(0);
                        row.append(x).append(',').append(y).append(',').append(z).append(',')
                           .append(chunkBiome).append(',')
                           .append(biome).append(',')
                           .append(typeAt(c, x, y, z).name()).append(',')
                           .append(above == Material.AIR).append(',')
                           .append((double) light).append(',')
                           .append(typeAt(c, x - 1, y, z).name()).append(',')   // Block_to_Left  (west)
                           .append(typeAt(c, x + 1, y, z).name()).append(',')   // Block_to_Right (east)
                           .append(typeAt(c, x, y - 1, z).name()).append(',')   // Block_Below
                           .append(above.name()).append(',')                    // Block_Above
                           .append(typeAt(c, x, y, z - 1).name()).append(',')   // Block_in_Front (north)
                           .append(typeAt(c, x, y, z + 1).name())               // Block_Behind   (south)
                           .append('\n');
                        w.append(row);
                    }
                }
            }
        }
        catch (IOException | RuntimeException e)
        {
            Files.deleteIfExists(part);
            throw e;
        }

        try
        {
            Files.move(part, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        }
        catch (AtomicMoveNotSupportedException e)
        {
            Files.move(part, file, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /**
     * Block type at chunk-local coordinates, reaching into a neighbour snapshot
     * when x or z is just outside the chunk. Outside the world's height range
     * this is {@code VOID_AIR}, matching what {@code Block#getRelative} returned.
     */
    private static Material typeAt(Capture c, int x, int y, int z)
    {
        if (y < c.worldMinY() || y >= c.worldMaxY()) return Material.VOID_AIR;
        if (x < 0) return c.west().getBlockType(ChunkVolume.SIZE_X - 1, y, z);
        if (x >= ChunkVolume.SIZE_X) return c.east().getBlockType(0, y, z);
        if (z < 0) return c.north().getBlockType(x, y, ChunkVolume.SIZE_Z - 1);
        if (z >= ChunkVolume.SIZE_Z) return c.south().getBlockType(x, y, 0);
        return c.centre().getBlockType(x, y, z);
    }

    private static ChunkSnapshot blocksOnly(Chunk chunk)
    {
        return chunk.getChunkSnapshot(false, false, false);
    }
}
