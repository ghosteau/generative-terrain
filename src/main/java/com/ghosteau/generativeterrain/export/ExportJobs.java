package com.ghosteau.generativeterrain.export;

import org.bukkit.plugin.Plugin;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Runs export jobs, at most one per player.
 *
 * <p>Each running job forces chunk loading and disk writes, so letting a player
 * stack several {@code /grabbiome} searches would multiply the load for no
 * benefit. A second request is refused until the first finishes or is cancelled
 * with {@code cancel}.
 */
public final class ExportJobs
{
    private final Plugin plugin;
    private final Map<UUID, ChunkExportJob> running = new ConcurrentHashMap<>();

    /**
     * Creates the registry.
     *
     * @param plugin plugin that owns the scheduled tasks
     */
    public ExportJobs(Plugin plugin)
    {
        this.plugin = plugin;
    }

    /**
     * Starts a job for a player unless they already have one.
     *
     * @param playerId the requesting player
     * @param request  what to export
     * @return false if the player already has a running job
     */
    public boolean start(UUID playerId, ExportRequest request)
    {
        ChunkExportJob job = new ChunkExportJob(plugin, playerId, request, this::finished);
        if (running.putIfAbsent(playerId, job) != null) return false;
        job.runTaskTimer(plugin, 1L, 1L);
        return true;
    }

    /**
     * Whether a player has an export running.
     *
     * @param playerId the player
     * @return true while their job is active
     */
    public boolean isRunning(UUID playerId)
    {
        return running.containsKey(playerId);
    }

    /**
     * Asks a player's job to stop at its next tick.
     *
     * @param playerId the player
     * @return false if they had nothing running
     */
    public boolean cancel(UUID playerId)
    {
        ChunkExportJob job = running.get(playerId);
        if (job == null) return false;
        job.requestCancel();
        return true;
    }

    /** Stops every job (plugin shutdown). Files already being written still complete. */
    public void cancelAll()
    {
        for (ChunkExportJob job : running.values())
        {
            job.requestCancel();
            try
            {
                job.cancel();
            }
            catch (IllegalStateException notScheduled)
            {
                // already stopped
            }
        }
        running.clear();
    }

    private void finished(ChunkExportJob job)
    {
        running.remove(job.playerId(), job);
    }
}
