package com.ghosteau.generativeterrain.export;

import org.bukkit.ChunkSnapshot;
import org.bukkit.World;

import java.nio.file.Path;
import java.util.Iterator;
import java.util.function.Function;
import java.util.function.Predicate;

/**
 * What an export job should do. The commands build one and hand it to
 * {@link ExportJobs#start}.
 *
 * @param world           world to read chunks from
 * @param candidates      chunks to examine, in order (usually a {@link RingOrder})
 * @param candidateCount  how many {@code candidates} yields, for progress messages
 * @param filter          which chunks to export; sees a snapshot with biomes, runs on the main thread
 * @param fileFor         output file for a matching chunk
 * @param maxMatches      stop after exporting this many chunks
 * @param description     short label for messages, e.g. {@code "biome TAIGA"}
 */
public record ExportRequest(World world,
                            Iterator<ChunkPos> candidates,
                            int candidateCount,
                            Predicate<ChunkSnapshot> filter,
                            Function<ChunkPos, Path> fileFor,
                            int maxMatches,
                            String description) { }
