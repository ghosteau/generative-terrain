package com.ghosteau.generativeterrain.export;

import org.bukkit.configuration.file.FileConfiguration;
import org.bukkit.plugin.java.JavaPlugin;

import java.nio.file.Path;

/**
 * The export root (admin-controlled, {@code config.yml}) and the current file
 * prefix (set in game with {@code /setdatapath}, persisted across restarts).
 *
 * <p>Before, the path lived in a static field: it was lost on every restart and
 * shared by everyone with no validation. See {@link ExportPaths} for the rules.
 */
public final class ExportSettings
{
    /** Config key: folder every export must stay inside (relative to the server folder). */
    public static final String ROOT_KEY = "export.root";
    /** Config key: current prefix, written by {@code /setdatapath}. */
    public static final String PREFIX_KEY = "export.prefix";

    private final JavaPlugin plugin;
    private final ExportPaths paths;
    private volatile String prefix;

    private ExportSettings(JavaPlugin plugin, ExportPaths paths, String prefix)
    {
        this.plugin = plugin;
        this.paths = paths;
        this.prefix = prefix;
    }

    /**
     * Reads both settings from the plugin's config, falling back to safe
     * defaults (and logging why) if the stored prefix is invalid.
     *
     * @param plugin the plugin whose {@code config.yml} to read
     * @return the settings
     */
    public static ExportSettings load(JavaPlugin plugin)
    {
        FileConfiguration cfg = plugin.getConfig();
        Path serverDir = Path.of("").toAbsolutePath();
        Path root = serverDir.resolve(cfg.getString(ROOT_KEY, ".")).normalize();

        String prefix;
        try
        {
            prefix = ExportPaths.normalizePrefix(cfg.getString(PREFIX_KEY, ExportPaths.DEFAULT_PREFIX));
        }
        catch (IllegalArgumentException e)
        {
            plugin.getLogger().warning("Ignoring invalid " + PREFIX_KEY + " in config.yml (" + e.getMessage()
                    + "); using " + ExportPaths.DEFAULT_PREFIX);
            prefix = ExportPaths.DEFAULT_PREFIX;
        }
        return new ExportSettings(plugin, new ExportPaths(root), prefix);
    }

    /**
     * The path resolver for the configured root.
     *
     * @return resolver confined to the export root
     */
    public ExportPaths paths()
    {
        return paths;
    }

    /**
     * The prefix new exports use.
     *
     * @return validated prefix, e.g. {@code block_dataset/cluster1}
     */
    public String prefix()
    {
        return prefix;
    }

    /**
     * Validates, stores and persists a new prefix. Call on the main thread.
     *
     * @param raw what the player typed
     * @return the normalised prefix that was stored
     * @throws IllegalArgumentException with a player-readable reason if rejected
     */
    public String setPrefix(String raw)
    {
        String normalized = ExportPaths.normalizePrefix(raw);
        this.prefix = normalized;
        plugin.getConfig().set(PREFIX_KEY, normalized);
        plugin.saveConfig();
        return normalized;
    }
}
