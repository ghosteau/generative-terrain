package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.export.ExportPaths;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.util.Chat;
import org.bukkit.entity.Player;

import java.nio.file.Path;
import java.util.List;

/**
 * {@code /setdatapath [prefix]}: chooses where chunk CSVs are written.
 *
 * <p>The argument is a file-name prefix inside the export folder, for example
 * {@code block_dataset/cluster1} (a trailing {@code .csv} is accepted and
 * dropped). Exports are then named {@code cluster1_<chunkX>_<chunkZ>.csv}, or
 * {@code cluster1_<TAG>_<chunkX>_<chunkZ>.csv} for targeted searches. Without an
 * argument it shows the current setting.
 *
 * <p>The export folder itself is set by the server admin in {@code config.yml}
 * ({@code export.root}, default: the server folder). In-game input cannot leave
 * it; see {@link ExportPaths} for the exact rules. The prefix is saved to
 * {@code config.yml}, so it survives restarts.
 */
public final class SetDataPathCommand extends PlayerCommand
{
    private final ExportSettings settings;

    /**
     * Creates the command.
     *
     * @param settings shared export settings to read and update
     */
    public SetDataPathCommand(ExportSettings settings)
    {
        super("generativeterrain.setdatapath");
        this.settings = settings;
    }

    @Override
    protected void execute(Player player, String label, String[] args)
    {
        if (args.length == 0)
        {
            describe(player, "Current export prefix: " + settings.prefix());
            Chat.info(player, "Usage: /" + label + " <folder/name>   e.g. /" + label + " block_dataset/cluster1");
            return;
        }
        if (args.length > 1)
        {
            Chat.error(player, "Spaces are not allowed in the path. Usage: /" + label + " <folder/name>");
            return;
        }

        try
        {
            String prefix = settings.setPrefix(args[0]);
            describe(player, "Export prefix set to: " + prefix);
        }
        catch (IllegalArgumentException e)
        {
            Chat.error(player, "Invalid path: " + e.getMessage());
        }
    }

    private void describe(Player player, String headline)
    {
        Chat.success(player, headline);
        ExportPaths paths = settings.paths();
        Path example = paths.chunkFile(settings.prefix(), "", 0, 0);
        Chat.info(player, "Files go to " + paths.folderOf(settings.prefix()) + " as " + example.getFileName());
    }

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        return args.length == 1 ? List.of(settings.prefix()) : List.of();
    }
}
