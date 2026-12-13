package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.export.RingOrder;
import com.ghosteau.generativeterrain.util.Chat;
import com.ghosteau.generativeterrain.util.ChunkVolume;
import com.ghosteau.generativeterrain.util.CommandArgs;
import org.bukkit.ChunkSnapshot;
import org.bukkit.Material;
import org.bukkit.World;
import org.bukkit.entity.Player;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * {@code /grabblock <block|cancel> [count] [searchRadius] [minPerChunk]}:
 * collects chunks that contain a block.
 *
 * <p>Searches outward and exports the first {@code count} chunks holding at
 * least {@code minPerChunk} of the block. Useful for over-sampling features the
 * model rarely sees (lots of WATER, JUNGLE_LOG, ...). Files are tagged with the
 * block: {@code <prefix>_WATER_<x>_<z>.csv}. Block names accept anything
 * {@link Material#matchMaterial} does ({@code water}, {@code minecraft:water}).
 */
public final class GrabBlockCommand extends ExportCommand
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
    public GrabBlockCommand(ExportJobs jobs, ExportSettings settings)
    {
        super(jobs, settings);
    }

    @Override
    protected void run(Player player, String label, String[] args)
    {
        if (args.length < 1)
        {
            Chat.error(player, "Usage: /" + label + " <block> [count] [searchRadius] [minPerChunk]");
            return;
        }
        Material block = Material.matchMaterial(args[0]);
        if (block == null || !block.isBlock() || block.isLegacy())
        {
            Chat.error(player, "Unknown block '" + args[0] + "'.");
            return;
        }
        int count = CommandArgs.intArg(args, 1, DEFAULT_COUNT, 1, MAX_COUNT);
        int radius = CommandArgs.intArg(args, 2, DEFAULT_RADIUS, 0, MAX_SEARCH_RADIUS);
        int minPerChunk = CommandArgs.intArg(args, 3, 1, 1, ChunkVolume.VOXELS);

        World world = player.getWorld();
        int minY = Math.max(world.getMinHeight(), ChunkVolume.MIN_Y);
        int maxY = Math.min(world.getMaxHeight() - 1, ChunkVolume.MAX_Y);
        Chat.success(player, "Searching up to " + RingOrder.size(radius) + " chunks for " + block
                + " (at least " + minPerChunk + " per chunk, want " + count + ")...");
        startSearch(player, radius,
                snapshot -> hasAtLeast(snapshot, block, minPerChunk, minY, maxY),
                block.name(), count, block.name());
    }

    /** True once the snapshot holds {@code min} blocks of {@code type}; stops counting early. */
    private static boolean hasAtLeast(ChunkSnapshot snapshot, Material type, int min, int minY, int maxY)
    {
        int found = 0;
        for (int y = minY; y <= maxY; y++)
        {
            for (int x = 0; x < ChunkVolume.SIZE_X; x++)
            {
                for (int z = 0; z < ChunkVolume.SIZE_Z; z++)
                {
                    if (snapshot.getBlockType(x, y, z) == type && ++found >= min) return true;
                }
            }
        }
        return false;
    }

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        if (args.length != 1) return List.of();
        List<String> options = new ArrayList<>();
        options.add("cancel");
        for (Material m : Material.values())
        {
            if (m.isBlock() && !m.isLegacy()) options.add(m.name().toLowerCase(Locale.ROOT));
        }
        return CommandArgs.complete(args[0], options);
    }
}
