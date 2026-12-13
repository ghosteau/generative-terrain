package com.ghosteau.generativeterrain;

import com.ghosteau.generativeterrain.commands.GenerateTerrainCommand;
import com.ghosteau.generativeterrain.commands.GrabBiomeCommand;
import com.ghosteau.generativeterrain.commands.GrabBlockCommand;
import com.ghosteau.generativeterrain.commands.GrabChunkAreaCommand;
import com.ghosteau.generativeterrain.commands.GrabChunkDataCommand;
import com.ghosteau.generativeterrain.commands.SetDataPathCommand;
import com.ghosteau.generativeterrain.export.ExportJobs;
import com.ghosteau.generativeterrain.export.ExportSettings;
import com.ghosteau.generativeterrain.model.ModelLoadException;
import com.ghosteau.generativeterrain.model.TerrainModel;
import org.bukkit.command.PluginCommand;
import org.bukkit.command.TabExecutor;
import org.bukkit.plugin.java.JavaPlugin;

import java.util.logging.Level;

/**
 * Plugin entry point: wires configuration, the model and the commands together.
 *
 * <p>Two halves share this plugin:
 * <ul>
 *   <li><b>Data collection</b> ({@code /grabchunkdata}, {@code /grabchunkarea},
 *       {@code /grabbiome}, {@code /grabblock}, {@code /setdatapath}) exports
 *       chunks as CSVs for the Python training pipeline in {@code ml/};</li>
 *   <li><b>Generation</b> ({@code /generateterrain}) runs the exported ONNX
 *       decoder to replace a chunk with generated terrain.</li>
 * </ul>
 * Collection works without a model. If the model files are missing or broken,
 * the reason is logged once at startup and {@code /generateterrain} says so.
 */
public final class GenerativeTerrain extends JavaPlugin
{
    private ExportJobs exportJobs;
    private GenerateTerrainCommand generateCommand;
    private TerrainModel model;

    /** Creates the plugin; Bukkit calls this, then {@link #onEnable()}. */
    public GenerativeTerrain()
    {
        super();
    }

    @Override
    public void onEnable()
    {
        saveDefaultConfig();   // also creates the data folder

        ExportSettings exportSettings = ExportSettings.load(this);
        exportJobs = new ExportJobs(this);
        register("setDataPath", new SetDataPathCommand(exportSettings));
        register("grabChunkData", new GrabChunkDataCommand(exportJobs, exportSettings));
        register("grabChunkArea", new GrabChunkAreaCommand(exportJobs, exportSettings));
        register("grabBiome", new GrabBiomeCommand(exportJobs, exportSettings));
        register("grabBlock", new GrabBlockCommand(exportJobs, exportSettings));

        model = loadModel();
        generateCommand = new GenerateTerrainCommand(this, model,
                GenerateTerrainCommand.Settings.from(getConfig().getConfigurationSection("generation")));
        register("generateTerrain", generateCommand);

        getLogger().info("Enabled. Exports go under " + exportSettings.paths().root()
                + "; terrain generation is " + (model != null ? "ready." : "unavailable (see above)."));
    }

    @Override
    public void onDisable()
    {
        if (exportJobs != null) exportJobs.cancelAll();
        if (generateCommand != null) generateCommand.shutdown();   // waits for in-flight inference
        if (model != null)
        {
            try
            {
                model.close();
            }
            catch (Exception e)
            {
                getLogger().log(Level.WARNING, "Error closing the ONNX session", e);
            }
            model = null;
        }
    }

    private TerrainModel loadModel()
    {
        int threads = Math.max(1, Math.min(getConfig().getInt("generation.inference-threads", 2),
                Runtime.getRuntime().availableProcessors()));
        try
        {
            TerrainModel loaded = TerrainModel.load(getDataFolder().toPath(), threads);
            getLogger().info("Terrain model loaded: " + loaded.describe());
            return loaded;
        }
        catch (ModelLoadException e)
        {
            getLogger().warning("Terrain generation disabled: " + e.getMessage());
            if (e.getCause() != null) getLogger().log(Level.FINE, "Model load failure", e.getCause());
            return null;
        }
        catch (LinkageError e)
        {
            // Native ONNX Runtime library failed to load (unsupported platform, or a /reload).
            getLogger().log(Level.SEVERE, "Terrain generation disabled: ONNX Runtime could not start."
                    + " Restart the server instead of using /reload.", e);
            return null;
        }
    }

    private void register(String name, TabExecutor executor)
    {
        PluginCommand command = getCommand(name);
        if (command == null)
        {
            getLogger().severe("Command '" + name + "' is missing from plugin.yml; it will not be available.");
            return;
        }
        command.setExecutor(executor);
        command.setTabCompleter(executor);
    }
}
