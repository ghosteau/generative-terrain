package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.util.Chat;
import org.bukkit.entity.Player;

import java.util.List;

/**
 * {@code /grabchunkdata [cancel]}: exports the chunk you are standing in.
 *
 * <p>Same output as {@code /grabchunkarea 0}: one CSV named
 * {@code <prefix>_<chunkX>_<chunkZ>.csv}. Including the coordinates means
 * repeated runs no longer overwrite the same file. The export runs in the
 * background; you get a message when the file is written.
 *
 * <p>The CSV schema is documented on
 * {@link com.ghosteau.generativeterrain.export.ChunkCsvWriter}.
 */
public final class GrabChunkDataCommand extends ExportCommand
{
    /**
     * Creates the command.
     *
     * @param jobs     job registry (one export per player)
     * @param settings export root and prefix
     */
    public GrabChunkDataCommand(ExportJobs jobs, ExportSettings settings)
    {
        super(jobs, settings);
    }

    @Override
    protected void run(Player player, String label, String[] args)
    {
        Chat.info(player, "Exporting your current chunk...");
        startSearch(player, 0, chunk -> true, "", 1, "your chunk");
    }

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        return args.length == 1 ? List.of("cancel") : List.of();
    }
}
