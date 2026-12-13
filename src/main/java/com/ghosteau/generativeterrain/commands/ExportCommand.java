package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ChunkPos;
import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportPaths;
import com.ghosteau.generativeterrain.export.ExportRequest;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.export.RingOrder;
import com.ghosteau.generativeterrain.util.Chat;
import com.ghosteau.generativeterrain.util.CommandArgs;
import org.bukkit.Chunk;
import org.bukkit.ChunkSnapshot;
import org.bukkit.World;
import org.bukkit.entity.Player;

import java.util.function.Predicate;

/**
 * Shared plumbing for the four data-collection commands: the {@code cancel}
 * sub-command, the one-job-per-player rule, and turning "search this radius for
 * chunks matching X" into an {@link ExportRequest}.
 */
abstract class ExportCommand extends PlayerCommand
{
    /** Permission node shared by all collection commands. */
    static final String PERMISSION = "generativeterrain.grabchunkdata";

    /** Largest search radius any command accepts: 65 x 65 = 4,225 chunks. */
    static final int MAX_SEARCH_RADIUS = 32;

    /** Largest number of matches a targeted search may collect in one run. */
    static final int MAX_COUNT = 512;

    private final ExportJobs jobs;
    private final ExportSettings settings;

    /**
     * Creates the command.
     *
     * @param jobs     job registry (one export per player)
     * @param settings export root and prefix
     */
    protected ExportCommand(ExportJobs jobs, ExportSettings settings)
    {
        super(PERMISSION);
        this.jobs = jobs;
        this.settings = settings;
    }

    @Override
    protected final void execute(Player player, String label, String[] args)
    {
        if (CommandArgs.isCancel(args))
        {
            if (jobs.cancel(player.getUniqueId())) Chat.warn(player, "Stopping your export...");
            else Chat.warn(player, "You don't have an export running.");
            return;
        }
        if (jobs.isRunning(player.getUniqueId()))
        {
            Chat.error(player, "You already have an export running. Use /" + label + " cancel to stop it.");
            return;
        }
        run(player, label, args);
    }

    /**
     * Command-specific parsing; call {@link #startSearch} to launch.
     *
     * @param player the player
     * @param label  the alias used
     * @param args   arguments (never {@code cancel})
     */
    protected abstract void run(Player player, String label, String[] args);

    /**
     * Starts a ring search around the player's chunk.
     *
     * @param player      the requesting player
     * @param radius      search radius in chunks (already clamped)
     * @param filter      which chunks to export
     * @param tag         label added to file names (sanitised); empty for none
     * @param maxMatches  stop after this many exports
     * @param description what is being searched for, for messages
     */
    protected final void startSearch(Player player, int radius, Predicate<ChunkSnapshot> filter,
                                     String tag, int maxMatches, String description)
    {
        World world = player.getWorld();
        Chunk center = player.getLocation().getChunk();
        String prefix = settings.prefix();   // captured: a /setdatapath mid-run won't split the output
        ExportPaths paths = settings.paths();

        ExportRequest request = new ExportRequest(
                world,
                new RingOrder(center.getX(), center.getZ(), radius),
                RingOrder.size(radius),
                filter,
                (ChunkPos pos) -> paths.chunkFile(prefix, tag, pos.x(), pos.z()),
                maxMatches,
                description);

        if (!jobs.start(player.getUniqueId(), request))
        {
            Chat.error(player, "You already have an export running.");
            return;
        }
        Chat.info(player, "Writing to " + paths.folderOf(prefix) + " (use cancel to stop).");
    }
}
