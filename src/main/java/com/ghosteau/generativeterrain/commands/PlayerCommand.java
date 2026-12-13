package com.ghosteau.generativeterrain.commands;

import com.ghosteau.generativeterrain.util.Chat;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.command.TabExecutor;
import org.bukkit.entity.Player;

import java.util.List;

/**
 * Base for commands that only make sense in game (they act on the player's
 * world and position).
 *
 * <p>Handles the checks every command used to repeat: reject the console, check
 * the permission node, then call {@link #execute}. {@code plugin.yml} also
 * declares the permission, so Bukkit checks it first; the check here keeps the
 * executors safe if they are ever registered some other way.
 */
abstract class PlayerCommand implements TabExecutor
{
    private final String permission;

    /**
     * Creates the command.
     *
     * @param permission node required to run it, e.g. {@code generativeterrain.grabchunkdata}
     */
    protected PlayerCommand(String permission)
    {
        this.permission = permission;
    }

    @Override
    public final boolean onCommand(CommandSender sender, Command command, String label, String[] args)
    {
        if (!(sender instanceof Player player))
        {
            Chat.error(sender, "You must be in-game to execute this command.");
            return true;
        }
        if (!player.hasPermission(permission))
        {
            Chat.error(player, "You don't have permission to use this command.");
            return true;
        }
        execute(player, label, args);
        return true;
    }

    /**
     * Runs the command for a player who passed the checks. Report problems to
     * the player directly; the return value of {@code onCommand} is always true,
     * so Bukkit never prints its generic usage line.
     *
     * @param player the player who ran it
     * @param label  the alias used
     * @param args   arguments after the command name
     */
    protected abstract void execute(Player player, String label, String[] args);

    @Override
    public List<String> onTabComplete(CommandSender sender, Command command, String alias, String[] args)
    {
        if (!(sender instanceof Player player) || !player.hasPermission(permission)) return List.of();
        return complete(player, args);
    }

    /**
     * Tab completions for the argument being typed ({@code args[args.length - 1]}).
     *
     * @param player the player typing
     * @param args   arguments so far, the last one possibly partial
     * @return suggestions; empty for none
     */
    protected List<String> complete(Player player, String[] args)
    {
        return List.of();
    }
}
