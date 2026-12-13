package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.export.RingOrder;
import com.ghosteau.generativeterrain.util.Biomes;
import com.ghosteau.generativeterrain.util.Chat;
import com.ghosteau.generativeterrain.util.CommandArgs;
import org.bukkit.World;
import org.bukkit.entity.Player;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * {@code /grabbiome <biome|cancel> [count] [searchRadius]}: collects chunks of
 * one biome.
 *
 * <p>Searches outward ring by ring and exports the first {@code count} chunks
 * whose biome label (see {@link Biomes#chunkLabel}) matches. Use it to balance
 * a FOREST/PLAINS-heavy dataset with rare biomes such as TAIGA or SAVANNA.
 * Files are tagged with the biome: {@code <prefix>_TAIGA_<x>_<z>.csv}.
 *
 * <p>The biome is checked against the server's biome registry first, so a typo
 * fails fast instead of silently generating thousands of chunks looking for a
 * biome that doesn't exist. Datapack biomes work too
 * ({@code /grabbiome terralith:alpine_grove}).
 */
public final class GrabBiomeCommand extends ExportCommand
{
    /** Chunks to collect when no count is given. */
    public static final int DEFAULT_COUNT = 16;
    /** Search radius when none is given. */
    public static final int DEFAULT_RADIUS = 12;

    /**
     * Creates the command.
     *
     * @param jobs     job registry (one export per player)
     * @param settings export root and prefix
     */
    public GrabBiomeCommand(ExportJobs jobs, ExportSettings settings)
    {
        super(jobs, settings);
    }

    @Override
    protected void run(Player player, String label, String[] args)
    {
        if (args.length < 1)
        {
            Chat.error(player, "Usage: /" + label + " <biome> [count] [searchRadius]");
            return;
        }
        Optional<String> target = Biomes.resolve(args[0]);
        if (target.isEmpty())
        {
            Chat.error(player, "Unknown biome '" + args[0] + "'. Press Tab after the command to see valid names.");
            return;
        }
        String biome = target.get();
        int count = CommandArgs.intArg(args, 1, DEFAULT_COUNT, 1, MAX_COUNT);
        int radius = CommandArgs.intArg(args, 2, DEFAULT_RADIUS, 0, MAX_SEARCH_RADIUS);

        World world = player.getWorld();
        int minY = world.getMinHeight();
        int maxY = world.getMaxHeight();
        Chat.success(player, "Searching up to " + RingOrder.size(radius) + " chunks for biome "
                + biome + " (want " + count + ")...");
        startSearch(player, radius,
                snapshot -> Biomes.chunkLabel(snapshot, minY, maxY).equals(biome),
                biome, count, "biome " + biome);
    }

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        if (args.length != 1) return List.of();
        List<String> options = new ArrayList<>(Biomes.allLabels());
        options.add("cancel");
        return CommandArgs.complete(args[0], options);
    }
}
