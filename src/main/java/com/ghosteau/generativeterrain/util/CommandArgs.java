package com.ghosteau.generativeterrain.util;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Argument helpers shared by the command executors.
 *
 * <p>All numeric arguments are clamped to a sane range. Commands that search the
 * world force chunk generation, so an unbounded radius or count from a typo
 * ({@code /grabbiome taiga 100000}) could stall the server for a long time.
 */
public final class CommandArgs
{
    private CommandArgs() { }

    /**
     * Parses {@code args[index]} as an integer, clamped to {@code [min, max]}.
     *
     * @param args     raw command arguments
     * @param index    position to read
     * @param fallback value used when the argument is absent or not a number
     * @param min      inclusive lower bound
     * @param max      inclusive upper bound
     * @return the parsed (or fallback) value, clamped
     */
    public static int intArg(String[] args, int index, int fallback, int min, int max)
    {
        int value = fallback;
        if (index < args.length)
        {
            try
            {
                value = Integer.parseInt(args[index].trim());
            }
            catch (NumberFormatException ignored)
            {
                // Keep the fallback; callers report the effective value back to the player.
            }
        }
        return clamp(value, min, max);
    }

    /**
     * Clamps {@code value} into {@code [min, max]}.
     *
     * @param value the value to clamp
     * @param min   inclusive lower bound
     * @param max   inclusive upper bound
     * @return {@code value} limited to the range
     */
    public static int clamp(int value, int min, int max)
    {
        return Math.max(min, Math.min(max, value));
    }

    /**
     * Whether the first argument is the word {@code cancel} (any case).
     *
     * @param args raw command arguments
     * @return true for {@code /command cancel ...}
     */
    public static boolean isCancel(String[] args)
    {
        return args.length > 0 && args[0].equalsIgnoreCase("cancel");
    }

    /**
     * Filters candidates to those starting with {@code prefix}, case-insensitive,
     * capped at 64 suggestions so huge lists (every block) stay responsive.
     *
     * @param prefix     what the player has typed so far
     * @param candidates all possible completions
     * @return matching completions, in input order
     */
    public static List<String> complete(String prefix, Iterable<String> candidates)
    {
        String p = prefix.toLowerCase(Locale.ROOT);
        List<String> out = new ArrayList<>();
        for (String c : candidates)
        {
            if (c.toLowerCase(Locale.ROOT).startsWith(p))
            {
                out.add(c);
                if (out.size() >= 64) break;
            }
        }
        return out;
    }
}
