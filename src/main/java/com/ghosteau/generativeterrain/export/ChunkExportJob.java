package com.ghosteau.generativeterrain.export;

import com.ghosteau.generativeterrain.util.Chat;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.kyori.adventure.text.format.TextDecoration;
import org.bukkit.Bukkit;
import org.bukkit.Chunk;
import org.bukkit.ChunkSnapshot;
import org.bukkit.World;
import org.bukkit.plugin.Plugin;
import org.bukkit.scheduler.BukkitRunnable;

import java.io.IOException;
import java.nio.file.Path;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.logging.Level;

/**
 * Walks an {@link ExportRequest}'s candidates and writes every matching chunk.
 *
 * <p>The job is a small state machine driven once per tick:
 * <ol>
 *   <li>request the next candidate with Paper's async chunk loader, so chunk
 *       <i>generation</i> (the slow part when exploring) happens off the main
 *       thread;</li>
 *   <li>when it arrives, snapshot it and test the filter;</li>
 *   <li>on a match, load the four neighbours (also async), snapshot them and
 *       hand the capture to an async task that streams the CSV to disk.</li>
 * </ol>
 * At most one chunk is in flight at a time and at most
 * {@value #MAX_PENDING_WRITES} files are being written at once, so memory and
 * disk pressure stay bounded however large the search.
 *
 * <p>The old task loaded chunks synchronously (generation stalled the tick) and
 * built each CSV on the main thread. It also kept running after its player
 * logged out. This one stops when the player leaves or cancels.
 */
final class ChunkExportJob extends BukkitRunnable
{
    private static final int MAX_PENDING_WRITES = 4;
    private static final int PROGRESS_EVERY = 25;

    private final Plugin plugin;
    private final UUID playerId;
    private final ExportRequest request;
    private final Consumer<ChunkExportJob> onFinish;
    private final World world;

    private final AtomicInteger pendingWrites = new AtomicInteger();
    private final AtomicInteger written = new AtomicInteger();
    private final AtomicInteger failed = new AtomicInteger();

    // Main-thread state.
    private boolean inFlight;
    private boolean finished;
    private int scanned;
    private int matched;
    private volatile boolean cancelRequested;

    ChunkExportJob(Plugin plugin, UUID playerId, ExportRequest request, Consumer<ChunkExportJob> onFinish)
    {
        this.plugin = plugin;
        this.playerId = playerId;
        this.request = request;
        this.onFinish = onFinish;
        this.world = request.world();
    }

    /** The player who started the job. */
    UUID playerId()
    {
        return playerId;
    }

    /** Asks the job to stop at its next tick. Safe from any thread. */
    void requestCancel()
    {
        cancelRequested = true;
    }

    @Override
    public void run()
    {
        if (finished) return;
        if (cancelRequested || Bukkit.getPlayer(playerId) == null)
        {
            finish(true);
            return;
        }
        if (inFlight || pendingWrites.get() >= MAX_PENDING_WRITES) return;

        if (matched >= request.maxMatches() || !request.candidates().hasNext())
        {
            if (pendingWrites.get() == 0) finish(false);
            return;
        }

        ChunkPos pos = request.candidates().next();
        scanned++;
        inFlight = true;
        world.getChunkAtAsync(pos.x(), pos.z(), true)
             .whenComplete((chunk, error) -> onMain(() -> onCandidateLoaded(pos, chunk, error)));

        if (scanned % PROGRESS_EVERY == 0)
        {
            Chat.later(plugin, playerId, Component.text("Scanned " + scanned + "/" + request.candidateCount()
                    + " (" + matched + "/" + request.maxMatches() + " collected)", NamedTextColor.GRAY));
        }
    }

    private void onCandidateLoaded(ChunkPos pos, Chunk chunk, Throwable error)
    {
        if (finished) return;
        if (error != null || chunk == null)
        {
            plugin.getLogger().log(Level.WARNING, "Could not load chunk " + pos, error);
            inFlight = false;
            return;
        }

        ChunkSnapshot centre = chunk.getChunkSnapshot(false, true, false);
        boolean match;
        try
        {
            match = request.filter().test(centre);
        }
        catch (RuntimeException e)
        {
            plugin.getLogger().log(Level.WARNING, "Filter failed on chunk " + pos, e);
            match = false;
        }
        if (!match)
        {
            inFlight = false;
            return;
        }

        matched++;   // reserve the slot now so maxMatches is never overshot
        CompletableFuture<Chunk> west = world.getChunkAtAsync(pos.x() - 1, pos.z(), true);
        CompletableFuture<Chunk> east = world.getChunkAtAsync(pos.x() + 1, pos.z(), true);
        CompletableFuture<Chunk> north = world.getChunkAtAsync(pos.x(), pos.z() - 1, true);
        CompletableFuture<Chunk> south = world.getChunkAtAsync(pos.x(), pos.z() + 1, true);
        CompletableFuture.allOf(west, east, north, south).whenComplete((ignored, error2) -> onMain(() ->
                onNeighboursLoaded(pos, centre, west, east, north, south, error2)));
    }

    private void onNeighboursLoaded(ChunkPos pos, ChunkSnapshot centre,
                                    CompletableFuture<Chunk> west, CompletableFuture<Chunk> east,
                                    CompletableFuture<Chunk> north, CompletableFuture<Chunk> south,
                                    Throwable error)
    {
        if (finished) return;
        inFlight = false;
        if (error != null)
        {
            matched--;
            plugin.getLogger().log(Level.WARNING, "Could not load neighbours of chunk " + pos, error);
            return;
        }

        ChunkCsvWriter.Capture capture = ChunkCsvWriter.capture(centre, pos.x(), pos.z(),
                world.getMinHeight(), world.getMaxHeight(), west.join(), east.join(), north.join(), south.join());
        Path out = request.fileFor().apply(pos);

        pendingWrites.incrementAndGet();
        Bukkit.getScheduler().runTaskAsynchronously(plugin, () ->
        {
            try
            {
                ChunkCsvWriter.write(out, capture);
                written.incrementAndGet();
            }
            catch (IOException | RuntimeException e)
            {
                failed.incrementAndGet();
                plugin.getLogger().log(Level.WARNING, "Failed to write " + out, e);
            }
            finally
            {
                pendingWrites.decrementAndGet();
            }
        });
    }

    private void finish(boolean cancelled)
    {
        finished = true;
        cancel();
        onFinish.accept(this);

        StringBuilder msg = new StringBuilder(cancelled ? "Export stopped. " : "Done. ")
                .append("Exported ").append(written.get()).append(" chunk CSV(s) (scanned ").append(scanned);
        if (failed.get() > 0) msg.append(", ").append(failed.get()).append(" failed, see console");
        if (pendingWrites.get() > 0) msg.append(", ").append(pendingWrites.get()).append(" still writing");
        msg.append(").");
        if (!cancelled && written.get() == 0 && request.maxMatches() > 0)
        {
            msg.append(" Nothing matched ").append(request.description()).append(" in range.");
        }

        NamedTextColor color = cancelled ? NamedTextColor.YELLOW : NamedTextColor.GREEN;
        Chat.later(plugin, playerId, Component.text("[!] " + msg, color).decorate(TextDecoration.BOLD));
    }

    /** Runs on the main thread: now if we are on it, otherwise next tick. */
    private void onMain(Runnable task)
    {
        if (Bukkit.isPrimaryThread()) task.run();
        else if (plugin.isEnabled()) Bukkit.getScheduler().runTask(plugin, task);
    }
}
