package com.ghosteau.generativeterrain.export;

import java.nio.file.Path;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Where chunk CSVs are allowed to go, and what they are called.
 *
 * <h2>The vulnerability this closes</h2>
 * {@code /setdatapath} used to accept any string ending in {@code .csv}, so
 * anyone with that permission could write files anywhere the server process
 * can: {@code ../../somewhere/else.csv}, {@code C:/Windows/...}, or another
 * plugin's data. Names built from player input ({@code /grabbiome <biome>}) were
 * also concatenated into file names unchecked.
 *
 * <p>Now every export resolves inside one <b>export root</b>, a folder chosen
 * by the server admin in {@code config.yml} (default: the server folder, which
 * is what relative paths meant before). In-game input can only pick a
 * <b>prefix</b> inside that root: plain folder and file names, no absolute paths,
 * no {@code ..}, no drive letters, no reserved device names. As a second line of
 * defence, every final path is checked to still be under the root.
 *
 * <h2>Naming</h2>
 * Files are {@code <prefix>[_<tag>]_<chunkX>_<chunkZ>.csv}, for example
 * {@code block_dataset/cluster1_TAIGA_-12_40.csv}. This matches the existing
 * dataset; the training code globs {@code *.csv} in one folder.
 */
public final class ExportPaths
{
    /** Prefix used until someone runs {@code /setdatapath}. */
    public static final String DEFAULT_PREFIX = "block_dataset/chunk";

    private static final Pattern SEGMENT = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,63}");
    private static final int MAX_SEGMENTS = 8;
    private static final Set<String> WINDOWS_RESERVED = Set.of(
            "CON", "PRN", "AUX", "NUL",
            "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
            "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9");

    private final Path root;

    /**
     * Creates the resolver for one export root.
     *
     * @param root folder all exports must stay inside (made absolute and normalised)
     */
    public ExportPaths(Path root)
    {
        this.root = root.toAbsolutePath().normalize();
    }

    /**
     * The export root.
     *
     * @return absolute, normalised root folder
     */
    public Path root()
    {
        return root;
    }

    /**
     * Validates and normalises a prefix typed in game.
     *
     * <p>Accepted: {@code cluster1}, {@code block_dataset/cluster1.csv},
     * {@code data\forest\run2} (a trailing {@code .csv} is dropped, backslashes
     * become slashes). Rejected: empty input, absolute paths, drive letters,
     * {@code .} or {@code ..} segments, hidden names, characters outside
     * {@code [A-Za-z0-9._-]}, Windows device names, and more than
     * {@value #MAX_SEGMENTS} levels.
     *
     * @param raw what the player typed
     * @return the prefix in canonical {@code folder/name} form
     * @throws IllegalArgumentException with a player-readable reason if rejected
     */
    public static String normalizePrefix(String raw)
    {
        String p = raw == null ? "" : raw.trim().replace('\\', '/');
        if (p.toLowerCase(Locale.ROOT).endsWith(".csv")) p = p.substring(0, p.length() - 4);
        if (p.isEmpty())
        {
            throw new IllegalArgumentException("The path is empty.");
        }
        if (p.startsWith("/") || p.matches("^[A-Za-z]:.*"))
        {
            throw new IllegalArgumentException("Use a path relative to the export folder, not an absolute path.");
        }
        String[] segments = p.split("/", -1);
        if (segments.length > MAX_SEGMENTS)
        {
            throw new IllegalArgumentException("Too many folder levels (max " + MAX_SEGMENTS + ").");
        }
        for (String s : segments)
        {
            if (s.isEmpty())
            {
                throw new IllegalArgumentException("Empty folder name (double or trailing slash).");
            }
            if (!SEGMENT.matcher(s).matches())
            {
                throw new IllegalArgumentException("'" + s + "' is not allowed. Use letters, digits, '.', '_' or '-'"
                        + " (not starting with '.' and up to 64 characters).");
            }
            String base = s.contains(".") ? s.substring(0, s.indexOf('.')) : s;
            if (WINDOWS_RESERVED.contains(base.toUpperCase(Locale.ROOT)))
            {
                throw new IllegalArgumentException("'" + s + "' is a reserved device name on Windows.");
            }
        }
        return String.join("/", segments);
    }

    /**
     * Makes a free-form label (biome or block name) safe for a file name:
     * anything outside {@code [A-Za-z0-9_-]} becomes {@code _}, capped at 64 chars.
     *
     * @param tag label such as {@code TAIGA} or {@code TERRALITH:ALPINE_GROVE}
     * @return a file-name-safe tag (possibly empty)
     */
    public static String sanitizeTag(String tag)
    {
        if (tag == null) return "";
        String safe = tag.replaceAll("[^A-Za-z0-9_-]", "_");
        return safe.length() > 64 ? safe.substring(0, 64) : safe;
    }

    /**
     * The CSV file for one chunk.
     *
     * @param prefix validated prefix from {@link #normalizePrefix}
     * @param tag    optional label (sanitised here); empty for none
     * @param chunkX chunk X coordinate
     * @param chunkZ chunk Z coordinate
     * @return absolute path under {@link #root()}
     * @throws IllegalArgumentException if the prefix is invalid or would escape the root
     */
    public Path chunkFile(String prefix, String tag, int chunkX, int chunkZ)
    {
        String safePrefix = normalizePrefix(prefix);
        String safeTag = sanitizeTag(tag);
        String name = safePrefix + (safeTag.isEmpty() ? "" : "_" + safeTag) + "_" + chunkX + "_" + chunkZ + ".csv";
        Path file = root.resolve(name).normalize();
        if (!file.startsWith(root))
        {
            throw new IllegalArgumentException("Export path escapes the export folder: " + name);
        }
        return file;
    }

    /**
     * The folder a prefix writes into, for messages ({@code block_dataset/cluster1} gives {@code <root>/block_dataset}).
     *
     * @param prefix validated prefix
     * @return absolute folder under {@link #root()}
     */
    public Path folderOf(String prefix)
    {
        Path probe = root.resolve(normalizePrefix(prefix)).normalize();
        Path parent = probe.getParent();
        return parent == null ? root : parent;
    }
}
