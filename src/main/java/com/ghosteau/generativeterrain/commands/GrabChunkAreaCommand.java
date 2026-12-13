package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.export.RingOrder;
import com.ghosteau.generativeterrain.util.Chat;
import com.ghosteau.generativeterrain.util.CommandArgs;
import org.bukkit.entity.Player;

import java.util.List;

/**
 * {@code /grabchunkarea [radius|cancel]}: exports every chunk in a square around you.
 *
 * <p>Radius is in chunks (default {@value #DEFAULT_RADIUS}, max
 * {@value #MAX_RADIUS}): radius 2 is 5 x 5 = 25 chunks, radius 8 is
 * 17 x 17 = 289. This is the fast way to build a general dataset; for
 * under-represented data use {@link GrabBiomeCommand} and {@link GrabBlockCommand}.
 */
public final class GrabChunkAreaCommand extends ExportCommand
{
    /** Radius used when none is given. */
    public static final int DEFAULT_RADIUS = 2;
    /** Largest accepted radius (289 chunks, about 2 GB of CSV). */
    public static final int MAX_RADIUS = 8;

    /**
     * Creates the command.
     *
     * @param jobs     job registry (one export per player)
     * @param settings export root and prefix
     */
    public GrabChunkAreaCommand(ExportJobs jobs, ExportSettings settings)
    {
        super(jobs, settings);
    }

    @Override
    protected void run(Player player, String label, String[] args)
    {
        int radius = CommandArgs.intArg(args, 0, DEFAULT_RADIUS, 0, MAX_RADIUS);
        int chunks = RingOrder.size(radius);
        Chat.success(player, "Exporting " + chunks + " chunks (radius " + radius + ")...");
        startSearch(player, radius, chunk -> true, "", chunks, "the area");
    }

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        return args.length == 1 ? CommandArgs.complete(args[0], List.of("1", "2", "4", "8", "cancel")) : List.of();
    }
}
