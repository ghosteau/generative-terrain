package com.ghosteau.generativeterrain.util;

import net.kyori.adventure.audience.Audience;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.kyori.adventure.text.format.TextDecoration;
import org.bukkit.Bukkit;
import org.bukkit.entity.Player;
import org.bukkit.plugin.Plugin;

import java.util.UUID;

/**
 * Small, consistent chat vocabulary for the plugin's commands.
 *
 * <p>Every message goes through one of four tones ({@link #info}, {@link #success},
 * {@link #warn}, {@link #error}) so the colours mean the same thing everywhere.
 * Messages are built with Adventure components (Paper's native text API) rather
 * than the deprecated {@code ChatColor} codes.
 *
 * <p>Background work (inference, file writes) must not touch player objects off
 * the main thread, and the player may have logged out by the time it finishes.
 * {@link #later} handles both: it hops to the main thread and re-resolves the
 * player by UUID, silently dropping the message if they are gone.
 */
public final class Chat
{
    private Chat() { }

    /**
     * Sends a neutral progress or status line.
     *
     * @param to      recipient (player or console)
     * @param message plain text to send
     */
    public static void info(Audience to, String message)
    {
        to.sendMessage(Component.text(message, NamedTextColor.GRAY));
    }

    /**
     * Sends a "this worked" line.
     *
     * @param to      recipient (player or console)
     * @param message plain text to send
     */
    public static void success(Audience to, String message)
    {
        to.sendMessage(Component.text(message, NamedTextColor.GREEN));
    }

    /**
     * Sends a "worked, but read this" line (fallbacks, clamped arguments).
     *
     * @param to      recipient (player or console)
     * @param message plain text to send
     */
    public static void warn(Audience to, String message)
    {
        to.sendMessage(Component.text(message, NamedTextColor.YELLOW));
    }

    /**
     * Sends a "this did not happen" line.
     *
     * @param to      recipient (player or console)
     * @param message plain text to send
     */
    public static void error(Audience to, String message)
    {
        to.sendMessage(Component.text(message, NamedTextColor.RED));
    }

    /**
     * Sends a headline: bold, coloured {@code [!]} prefix, used for job completion.
     *
     * @param to      recipient (player or console)
     * @param color   colour of the whole line
     * @param message plain text to send
     */
    public static void headline(Audience to, NamedTextColor color, String message)
    {
        to.sendMessage(Component.text("[!] " + message, color).decorate(TextDecoration.BOLD));
    }

    /**
     * Thread-safe delivery to a player who may have logged out.
     *
     * <p>Runs immediately when called on the main thread, otherwise schedules
     * onto it. Does nothing if the plugin is disabled or the player is offline.
     *
     * @param plugin   owning plugin (used for scheduling)
     * @param playerId recipient's UUID
     * @param message  the component to deliver
     */
    public static void later(Plugin plugin, UUID playerId, Component message)
    {
        Runnable deliver = () ->
        {
            Player player = Bukkit.getPlayer(playerId);
            if (player != null) player.sendMessage(message);
        };
        if (Bukkit.isPrimaryThread())
        {
            deliver.run();
        }
        else if (plugin.isEnabled())
        {
            Bukkit.getScheduler().runTask(plugin, deliver);
        }
    }
}
