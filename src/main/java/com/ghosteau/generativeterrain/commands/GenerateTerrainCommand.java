package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.model.BlockPalette;
import com.ghosteau.generativeterrain.model.GroupGrid;
import com.ghosteau.generativeterrain.model.TerrainModel;
import com.ghosteau.generativeterrain.model.TerrainPostProcessor;
import com.ghosteau.generativeterrain.util.Biomes;
import com.ghosteau.generativeterrain.util.Chat;
import com.ghosteau.generativeterrain.util.ChunkVolume;
import com.ghosteau.generativeterrain.util.CommandArgs;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.kyori.adventure.text.format.TextDecoration;
import org.bukkit.Bukkit;
import org.bukkit.Chunk;
import org.bukkit.World;
import org.bukkit.block.Block;
import org.bukkit.block.data.BlockData;
import org.bukkit.block.data.type.Leaves;
import org.bukkit.configuration.ConfigurationSection;
import org.bukkit.entity.Player;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.scheduler.BukkitRunnable;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalInt;
import java.util.SplittableRandom;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Level;

/**
 * {@code /generateterrain [chunkX chunkZ] [style <name|id>] [seed <n>]} and
 * {@code /generateterrain cancel}: replaces a chunk with terrain from the model.
 *
 * <h2>What happens, and on which thread</h2>
 * <ol>
 *   <li><b>main</b>: parse arguments, load the target chunk asynchronously, pin
 *       it with a plugin chunk ticket so it can't unload mid-write, and read its
 *       biome label ({@link Biomes#chunkLabel}, the same rule the dataset
 *       used);</li>
 *   <li><b>inference worker</b> (one dedicated thread, so concurrent requests
 *       queue instead of fighting for CPU): run the decoder
 *       ({@link TerrainModel#generate}), post-process
 *       ({@link TerrainPostProcessor}) and choose concrete blocks
 *       ({@link BlockPalette#expand});</li>
 *   <li><b>main</b>: place blocks bottom-up in slices limited to a time budget
 *       per tick ({@code generation.placement-budget-ms}) so the server keeps
 *       its tick rate.</li>
 * </ol>
 *
 * <h2>Styles and seeds</h2>
 * Style 0 ({@code BASE}) is vanilla-like terrain; higher ids are styles
 * fine-tuned on someone's own map (listed in {@code style_mapping.json}). Every
 * run reports its seed; passing it back with {@code seed <n>} reproduces the
 * same latent, which makes side-by-side style comparisons fair:
 * {@code /generateterrain style BASE seed 42} versus
 * {@code /generateterrain style myworld seed 42}.
 *
 * <h2>Safety</h2>
 * Generation overwrites the chunk, so the command refuses rather than guesses:
 * malformed coordinates are an error (previously they silently fell back to
 * the player's own chunk), worlds whose height range doesn't match the model are
 * rejected, two jobs may not target the same chunk, and the model refuses to load
 * at all without its group mapping (previously every voxel decoded to air).
 */
public final class GenerateTerrainCommand extends PlayerCommand
{
    /** Permission node for generating terrain. */
    public static final String PERMISSION = "generativeterrain.generateterrain";

    /**
     * Tunables from the {@code generation} section of {@code config.yml}.
     *
     * @param oreDensity          multiplier on ore scatter probabilities (0 disables ores)
     * @param placementBudgetNanos main-thread time allowed for block placement per tick
     */
    public record Settings(double oreDensity, long placementBudgetNanos)
    {
        /**
         * Reads the settings, clamping each to a safe range.
         *
         * @param section the {@code generation} config section (may be null)
         * @return the settings
         */
        public static Settings from(ConfigurationSection section)
        {
            double ore = section == null ? 1.0 : section.getDouble("ore-density", 1.0);
            int budgetMs = section == null ? 8 : section.getInt("placement-budget-ms", 8);
            return new Settings(Math.max(0.0, Math.min(10.0, ore)),
                    TimeUnit.MILLISECONDS.toNanos(CommandArgs.clamp(budgetMs, 1, 40)));
        }
    }

    /** One player's generation, shared between the threads that work on it. */
    private static final class Job
    {
        final UUID playerId;
        final World world;
        final int chunkX;
        final int chunkZ;
        final int styleId;
        final String styleName;
        final long seed;
        final SplittableRandom rng;
        final AtomicBoolean cancelled = new AtomicBoolean();
        final AtomicBoolean finished = new AtomicBoolean();
        volatile Chunk chunk;                  // set once loaded and ticketed (main thread)
        volatile BukkitRunnable placement;     // set when placement starts (main thread)

        Job(UUID playerId, World world, int chunkX, int chunkZ, int styleId, String styleName, long seed)
        {
            this.playerId = playerId;
            this.world = world;
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
            this.styleId = styleId;
            this.styleName = styleName;
            this.seed = seed;
            this.rng = new SplittableRandom(seed);
        }

        boolean targets(World w, int x, int z)
        {
            return world.equals(w) && chunkX == x && chunkZ == z;
        }
    }

    private final JavaPlugin plugin;
    private final TerrainModel model;
    private final BlockPalette palette;
    private final Settings settings;
    private final ExecutorService inference;
    private final Map<UUID, Job> jobs = new ConcurrentHashMap<>();

    /**
     * Creates the command.
     *
     * @param plugin   owning plugin
     * @param model    the loaded model, or {@code null} if loading failed (the
     *                 command then explains that generation is unavailable)
     * @param settings tunables from config
     */
    public GenerateTerrainCommand(JavaPlugin plugin, TerrainModel model, Settings settings)
    {
        super(PERMISSION);
        this.plugin = plugin;
        this.model = model;
        this.settings = settings;
        this.palette = model == null ? null : new BlockPalette(model.groups());
        this.inference = Executors.newSingleThreadExecutor(r ->
        {
            Thread t = new Thread(r, "GenerativeTerrain-inference");
            t.setDaemon(true);
            return t;
        });
        if (palette != null && !palette.unmappedGroups().isEmpty())
        {
            plugin.getLogger().warning("Block groups with no matching block (rendered as stone): "
                    + palette.unmappedGroups());
        }
    }

    // ----------------------------------------------------------------- command

    @Override
    protected void execute(Player player, String label, String[] args)
    {
        if (model == null)
        {
            Chat.error(player, "The terrain model isn't loaded. Check the server log for the reason.");
            return;
        }
        UUID id = player.getUniqueId();
        if (CommandArgs.isCancel(args))
        {
            Job job = jobs.get(id);
            if (job == null) Chat.warn(player, "You don't have a terrain generation in progress.");
            else
            {
                job.cancelled.set(true);
                Chat.warn(player, "Cancelling... (blocks already placed stay placed)");
            }
            return;
        }
        if (jobs.containsKey(id))
        {
            Chat.error(player, "You already have a generation in progress. Use /" + label + " cancel to stop it.");
            return;
        }

        // ---- parse: [chunkX chunkZ] [style <name|id>] [seed <n>], in any order
        List<String> positional = new ArrayList<>();
        String styleToken = null;
        Long seed = null;
        for (int i = 0; i < args.length; i++)
        {
            String a = args[i];
            if (a.equalsIgnoreCase("style") || a.equalsIgnoreCase("seed"))
            {
                if (i + 1 >= args.length)
                {
                    Chat.error(player, "'" + a + "' needs a value, e.g. /" + label + " " + a.toLowerCase(Locale.ROOT) + " 42");
                    return;
                }
                String value = args[++i];
                if (a.equalsIgnoreCase("style")) styleToken = value;
                else
                {
                    try { seed = Long.parseLong(value); }
                    catch (NumberFormatException e)
                    {
                        Chat.error(player, "Seed must be a whole number, got '" + value + "'.");
                        return;
                    }
                }
            }
            else positional.add(a);
        }

        World world = player.getWorld();
        int chunkX;
        int chunkZ;
        if (positional.isEmpty())
        {
            Chunk here = player.getLocation().getChunk();
            chunkX = here.getX();
            chunkZ = here.getZ();
        }
        else if (positional.size() == 2)
        {
            try
            {
                chunkX = Integer.parseInt(positional.get(0));
                chunkZ = Integer.parseInt(positional.get(1));
            }
            catch (NumberFormatException e)
            {
                Chat.error(player, "Chunk coordinates must be whole numbers (chunk, not block, coordinates).");
                return;
            }
        }
        else
        {
            Chat.error(player, "Usage: /" + label + " [chunkX chunkZ] [style <name|id>] [seed <n>] | cancel");
            return;
        }

        int styleId = 0;
        String styleName = TerrainModel.BASE_STYLE;
        if (styleToken != null)
        {
            OptionalInt resolved = model.resolveStyle(styleToken);
            if (resolved.isEmpty())
            {
                Chat.error(player, "Unknown style '" + styleToken + "'. Available: "
                        + String.join(", ", model.styles().keySet()));
                return;
            }
            styleId = resolved.getAsInt();
            styleName = styleToken;
            if (styleId != 0 && !model.supportsStyles())
            {
                Chat.warn(player, "This model has no style input; generating with the base style.");
                styleId = 0;
                styleName = TerrainModel.BASE_STYLE;
            }
        }

        if (world.getMinHeight() > ChunkVolume.MIN_Y || world.getMaxHeight() <= ChunkVolume.MAX_Y)
        {
            Chat.error(player, "This world's height range (" + world.getMinHeight() + " to " + (world.getMaxHeight() - 1)
                    + ") doesn't cover the model's " + ChunkVolume.MIN_Y + " to " + ChunkVolume.MAX_Y + " overworld volume.");
            return;
        }
        for (Job other : jobs.values())
        {
            if (other.targets(world, chunkX, chunkZ))
            {
                Chat.error(player, "Someone is already generating that chunk.");
                return;
            }
        }

        long actualSeed = seed != null ? seed : ThreadLocalRandom.current().nextLong();
        Job job = new Job(id, world, chunkX, chunkZ, styleId, styleName, actualSeed);
        int ahead = jobs.size();
        jobs.put(id, job);

        Chat.success(player, "Generating chunk " + chunkX + ", " + chunkZ
                + (positional.isEmpty() ? " (where you stand)" : "")
                + (styleId != 0 ? " in style '" + styleName + "'" : "") + ", seed " + actualSeed + ".");
        if (ahead > 0) Chat.info(player, ahead + " other generation(s) in progress; yours is queued.");
        Chat.info(player, "Use /" + label + " cancel to stop.");

        world.getChunkAtAsync(chunkX, chunkZ, true)
             .whenComplete((chunk, error) -> onMain(() -> onChunkReady(job, chunk, error)));
    }

    // ----------------------------------------------------------------- pipeline

    private void onChunkReady(Job job, Chunk chunk, Throwable error)
    {
        if (job.cancelled.get())
        {
            finish(job, false, "Terrain generation cancelled.");
            return;
        }
        if (error != null || chunk == null)
        {
            fail(job, "Could not load the chunk", error);
            return;
        }
        chunk.addPluginChunkTicket(plugin);
        job.chunk = chunk;

        String biome = Biomes.chunkLabel(chunk.getChunkSnapshot(false, true, false),
                job.world.getMinHeight(), job.world.getMaxHeight());
        tell(job, Component.text("Biome " + biome + (model.knowsBiome(biome) ? "" : " is not in the training data;"
                + " using the model's generic terrain") + ". Running the model...", NamedTextColor.AQUA));

        try
        {
            inference.execute(() -> infer(job, biome));
        }
        catch (RejectedExecutionException e)
        {
            fail(job, "The plugin is shutting down", e);
        }
    }

    /** Runs on the inference thread: model, post-processing, block choice. No world access. */
    private void infer(Job job, String biome)
    {
        if (job.cancelled.get())
        {
            onMain(() -> finish(job, false, "Terrain generation cancelled."));
            return;
        }
        try
        {
            long start = System.nanoTime();
            GroupGrid grid = model.generate(biome, job.styleId, job.rng);
            TerrainPostProcessor.process(grid, model.groups(), settings.oreDensity(), job.rng);
            BlockData[] plan = palette.expand(grid);
            long ms = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
            onMain(() -> startPlacement(job, plan, ms));
        }
        catch (Exception | LinkageError e)
        {
            onMain(() -> fail(job, "Model inference failed", e));
        }
    }

    private void startPlacement(Job job, BlockData[] plan, long inferenceMs)
    {
        if (job.cancelled.get())
        {
            finish(job, false, "Terrain generation cancelled.");
            return;
        }
        tell(job, Component.text("Model finished in " + inferenceMs + " ms. Placing blocks...", NamedTextColor.YELLOW));
        BukkitRunnable task = new PlacementTask(job, plan);
        job.placement = task;
        task.runTaskTimer(plugin, 1L, 1L);
    }

    /** Places the planned blocks bottom-up, a time-boxed slice per tick. */
    private final class PlacementTask extends BukkitRunnable
    {
        private static final int LAYER = ChunkVolume.SIZE_X * ChunkVolume.SIZE_Z;

        private final Job job;
        private final BlockData[] plan;
        private final Chunk chunk;
        private int cursor;
        private int changed;
        private int lastReported = -1;

        PlacementTask(Job job, BlockData[] plan)
        {
            this.job = job;
            this.plan = plan;
            this.chunk = job.chunk;
        }

        @Override
        public void run()
        {
            if (job.cancelled.get())
            {
                cancel();
                finish(job, false, "Terrain generation cancelled after " + changed + " block changes.");
                return;
            }

            long deadline = System.nanoTime() + settings.placementBudgetNanos();
            while (cursor < plan.length)
            {
                // y-major order: finish one horizontal layer before starting the next.
                int localY = cursor / LAYER;
                int inLayer = cursor % LAYER;
                int x = inLayer / ChunkVolume.SIZE_Z;
                int z = inLayer % ChunkVolume.SIZE_Z;
                BlockData target = plan[(x * ChunkVolume.HEIGHT + localY) * ChunkVolume.SIZE_Z + z];

                Block block = chunk.getBlock(x, localY + ChunkVolume.MIN_Y, z);
                // Leaves are always written so existing (decaying) leaves become persistent.
                if (block.getType() != target.getMaterial() || target instanceof Leaves)
                {
                    block.setBlockData(target, false);   // no physics: no cascades mid-build
                    changed++;
                }
                cursor++;
                if ((cursor & 255) == 0 && System.nanoTime() > deadline) break;
            }

            int percent = (int) (cursor * 100L / plan.length);
            if (percent / 10 > lastReported / 10 && percent < 100)
            {
                lastReported = percent;
                tell(job, Component.text("Progress: " + percent + "% (" + changed + " blocks changed)", NamedTextColor.GRAY));
            }
            if (cursor >= plan.length)
            {
                cancel();
                finish(job, true, "Terrain generation complete: " + changed + " blocks changed (seed " + job.seed + ").");
            }
        }
    }

    // ------------------------------------------------------------- lifecycle

    /** Ends a job exactly once: releases the chunk ticket, forgets the job, tells the player. Main thread. */
    private void finish(Job job, boolean success, String message)
    {
        if (!job.finished.compareAndSet(false, true)) return;
        jobs.remove(job.playerId, job);
        Chunk chunk = job.chunk;
        if (chunk != null) chunk.removePluginChunkTicket(plugin);
        NamedTextColor color = success ? NamedTextColor.GREEN : NamedTextColor.YELLOW;
        tell(job, Component.text("[!] " + message, color).decorate(TextDecoration.BOLD));
    }

    private void fail(Job job, String what, Throwable error)
    {
        plugin.getLogger().log(Level.SEVERE, what + " for chunk " + job.chunkX + "," + job.chunkZ, error);
        job.cancelled.set(true);
        if (!job.finished.compareAndSet(false, true)) return;
        jobs.remove(job.playerId, job);
        Chunk chunk = job.chunk;
        if (chunk != null) chunk.removePluginChunkTicket(plugin);
        String detail = error == null || error.getMessage() == null ? "" : ": " + error.getMessage();
        tell(job, Component.text("[!] " + what + detail, NamedTextColor.RED).decorate(TextDecoration.BOLD));
    }

    /**
     * Stops all generations and the inference thread (plugin shutdown). Blocks
     * up to five seconds for a running inference to finish, so the caller can
     * close the model safely afterwards.
     */
    public void shutdown()
    {
        for (Job job : jobs.values())
        {
            job.cancelled.set(true);
            BukkitRunnable task = job.placement;
            if (task != null && !task.isCancelled()) task.cancel();
            Chunk chunk = job.chunk;
            if (chunk != null) chunk.removePluginChunkTicket(plugin);
        }
        jobs.clear();
        inference.shutdownNow();
        try
        {
            if (!inference.awaitTermination(5, TimeUnit.SECONDS))
            {
                plugin.getLogger().warning("Inference thread did not stop within 5 s.");
            }
        }
        catch (InterruptedException e)
        {
            Thread.currentThread().interrupt();
        }
    }

    private void tell(Job job, Component message)
    {
        Chat.later(plugin, job.playerId, message);
    }

    private void onMain(Runnable task)
    {
        if (Bukkit.isPrimaryThread()) task.run();
        else if (plugin.isEnabled()) Bukkit.getScheduler().runTask(plugin, task);
    }

    // ------------------------------------------------------------- completion

    @Override
    protected List<String> complete(Player player, String[] args)
    {
        if (model == null) return List.of();
        String current = args[args.length - 1];
        String previous = args.length >= 2 ? args[args.length - 2] : "";
        if (previous.equalsIgnoreCase("style")) return CommandArgs.complete(current, model.styles().keySet());
        if (previous.equalsIgnoreCase("seed")) return List.of();

        Chunk here = player.getLocation().getChunk();
        List<String> options = new ArrayList<>(List.of("style", "seed"));
        if (args.length == 1)
        {
            options.add("cancel");
            options.add(Integer.toString(here.getX()));
        }
        else if (args.length == 2 && isInteger(args[0]))
        {
            return List.of(Integer.toString(here.getZ()));
        }
        return CommandArgs.complete(current, options);
    }

    private static boolean isInteger(String s)
    {
        try
        {
            Integer.parseInt(s);
            return true;
        }
        catch (NumberFormatException e)
        {
            return false;
        }
    }
}
