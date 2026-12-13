package com.ghosteau.generativeterrain.model;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import com.ghosteau.generativeterrain.util.ChunkVolume;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.io.Reader;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalInt;
import java.util.random.RandomGenerator;

/**
 * The trained terrain decoder (STEVE) plus the vocabularies needed to talk to it.
 *
 * <h2>The contract with the Python export</h2>
 * The ONNX graph written by {@code gt_terrain.export} takes:
 * <ul>
 *   <li>{@code z}: float latent, e.g. {@code [1, 8, 4, 16, 4]} (read from the graph);</li>
 *   <li>{@code biome_id}: int64 {@code [1]};</li>
 *   <li>{@code style_id}: int64 {@code [1]}, only on style-conditioned models;</li>
 * </ul>
 * and returns {@code logits}: float {@code [1, classes, 16, 384, 16]}. The three
 * JSON files in the plugin folder translate between names and ids. This class
 * hides all of that behind {@link #generate}: biome label and style in, a grid
 * of group ids out.
 *
 * <h2>Threading</h2>
 * Immutable after {@link #load}. {@code OrtSession.run} is thread-safe, so
 * {@link #generate} may be called from any thread. Do not {@link #close} while
 * a generation is running.
 */
public final class TerrainModel implements AutoCloseable
{
    /** The exported decoder graph. */
    public static final String MODEL_FILE = "terrain_vae_decoder.onnx";
    /** {@code {id: GROUP_NAME}}: model class to block group. */
    public static final String GROUP_MAPPING_FILE = "block_group_mapping.json";
    /** {@code {BIOME_NAME: id}}: biome label to embedding row. */
    public static final String BIOME_MAPPING_FILE = "biome_id_mapping.json";
    /** {@code {STYLE_NAME: id}}: optional, present on style-conditioned models. */
    public static final String STYLE_MAPPING_FILE = "style_mapping.json";
    /** Name of the vanilla style every model has at id 0. */
    public static final String BASE_STYLE = "BASE";

    /** Reserved biome row trained (via biome dropout) on generic terrain. */
    private static final String UNKNOWN_BIOME = "UNKNOWN";

    private final OrtSession session;
    private final OrtEnvironment env;
    private final long[] zShape;
    private final int zCount;
    private final boolean hasStyleInput;
    private final GroupMapping groups;
    private final Map<String, Integer> biomeIds;
    private final Map<String, Integer> styleIds;
    private final int fallbackBiomeId;

    private TerrainModel(OrtEnvironment env, OrtSession session, long[] zShape, boolean hasStyleInput,
                         GroupMapping groups, Map<String, Integer> biomeIds, Map<String, Integer> styleIds)
    {
        this.env = env;
        this.session = session;
        this.zShape = zShape;
        this.zCount = (int) Arrays.stream(zShape).reduce(1, Math::multiplyExact);
        this.hasStyleInput = hasStyleInput;
        this.groups = groups;
        this.biomeIds = biomeIds;
        this.styleIds = styleIds;
        this.fallbackBiomeId = biomeIds.getOrDefault(UNKNOWN_BIOME, 0);
    }

    // ------------------------------------------------------------------ loading

    /**
     * Loads the decoder and its mappings from a folder (normally the plugin's
     * data folder).
     *
     * @param folder         folder holding {@value #MODEL_FILE} and the JSON mappings
     * @param inferenceThreads intra-op threads ONNX Runtime may use per generation
     * @return the ready model
     * @throws ModelLoadException if a required file is missing or inconsistent
     */
    public static TerrainModel load(Path folder, int inferenceThreads) throws ModelLoadException
    {
        Path modelFile = folder.resolve(MODEL_FILE);
        if (!Files.isRegularFile(modelFile))
        {
            throw new ModelLoadException("Model file not found: " + modelFile
                    + ". Copy it (and the JSON mappings) from ml/artifacts/ into the plugin folder.");
        }

        // The group mapping is required: without it every class would decode to air,
        // and generating would erase the chunk.
        GroupMapping groups = new GroupMapping(readIntKeyed(folder.resolve(GROUP_MAPPING_FILE)));
        Map<String, Integer> biomes = upperCaseKeys(readNameKeyed(folder.resolve(BIOME_MAPPING_FILE), true));
        Map<String, Integer> styles = upperCaseKeys(readNameKeyed(folder.resolve(STYLE_MAPPING_FILE), false));
        styles.putIfAbsent(BASE_STYLE, 0);

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession session = null;
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions())
        {
            options.setIntraOpNumThreads(Math.max(1, inferenceThreads));
            options.setInterOpNumThreads(1);
            session = env.createSession(modelFile.toString(), options);

            Map<String, NodeInfo> inputs = session.getInputInfo();
            if (!inputs.containsKey("z") || !inputs.containsKey("biome_id"))
            {
                throw new ModelLoadException("Graph inputs are " + inputs.keySet()
                        + "; expected at least 'z' and 'biome_id'. Re-export with gt_terrain.export.");
            }
            long[] zShape = staticShape(inputs.get("z"));
            boolean hasStyle = inputs.containsKey("style_id");

            TerrainModel model = new TerrainModel(env, session, zShape, hasStyle, groups,
                    Collections.unmodifiableMap(biomes), sortedById(styles));
            session = null;   // ownership transferred
            return model;
        }
        catch (OrtException e)
        {
            throw new ModelLoadException("ONNX Runtime could not open " + modelFile + ": " + e.getMessage(), e);
        }
        finally
        {
            if (session != null) closeQuietly(session);
        }
    }

    // --------------------------------------------------------------- generation

    /**
     * Generates one chunk: samples a fresh latent, runs the decoder once and
     * takes the most likely group for every voxel.
     *
     * <p>No post-processing is applied; see {@link TerrainPostProcessor}.
     *
     * @param biomeLabel canonical biome label (unknown labels use the UNKNOWN row)
     * @param styleId    style id from {@link #resolveStyle}; ignored by models without styles
     * @param rng        randomness for the latent (seed it for reproducible terrain)
     * @return a {@code 16 x 384 x 16} grid of group ids, local Y 0 = world Y -64
     * @throws OrtException if inference fails or the output has an unexpected shape
     */
    public GroupGrid generate(String biomeLabel, int styleId, RandomGenerator rng) throws OrtException
    {
        float[] z = new float[zCount];
        for (int i = 0; i < zCount; i++) z[i] = (float) rng.nextGaussian();

        Map<String, OnnxTensor> inputs = new HashMap<>(4);
        try (OnnxTensor zTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(z), zShape);
             OnnxTensor biomeTensor = OnnxTensor.createTensor(env, new long[]{biomeId(biomeLabel)});
             OnnxTensor styleTensor = hasStyleInput ? OnnxTensor.createTensor(env, new long[]{styleId}) : null)
        {
            inputs.put("z", zTensor);
            inputs.put("biome_id", biomeTensor);
            if (styleTensor != null) inputs.put("style_id", styleTensor);

            try (OrtSession.Result result = session.run(inputs))
            {
                OnnxValue out = result.get(0);
                if (!(out instanceof OnnxTensor logits))
                {
                    throw new OrtException("Decoder output is not a tensor: " + out.getInfo());
                }
                return argmax(logits);
            }
        }
    }

    /**
     * Argmax over the class axis, straight from ONNX Runtime's buffer into the grid.
     *
     * <p>Iterates class-major so both the logits and the running maximum are read
     * sequentially. The old code materialised a {@code float[1][C][16][384][16]}
     * (tens of thousands of small arrays) just to read each value once.
     */
    private static GroupGrid argmax(OnnxTensor logits) throws OrtException
    {
        long[] shape = logits.getInfo().getShape();
        if (shape.length != 5 || shape[0] != 1 || shape[2] != ChunkVolume.SIZE_X
                || shape[3] != ChunkVolume.HEIGHT || shape[4] != ChunkVolume.SIZE_Z)
        {
            throw new OrtException("Unexpected decoder output shape " + Arrays.toString(shape)
                    + "; expected [1, classes, 16, 384, 16]");
        }
        int classes = (int) shape[1];
        GroupGrid grid = new GroupGrid(ChunkVolume.SIZE_X, ChunkVolume.HEIGHT, ChunkVolume.SIZE_Z, ChunkVolume.MIN_Y);
        int voxels = grid.volume();

        FloatBuffer buf = logits.getFloatBuffer();   // one bulk copy out of native memory
        int[] cells = grid.cells();
        float[] best = new float[voxels];
        Arrays.fill(best, Float.NEGATIVE_INFINITY);
        for (int c = 0; c < classes; c++)
        {
            int base = c * voxels;
            for (int i = 0; i < voxels; i++)
            {
                float v = buf.get(base + i);
                if (v > best[i])
                {
                    best[i] = v;
                    cells[i] = c;
                }
            }
        }
        return grid;
    }

    // ---------------------------------------------------------------- lookups

    /**
     * Embedding row for a biome label.
     *
     * @param biomeLabel canonical label, e.g. {@code FOREST}
     * @return its id, or the UNKNOWN row (0 on older models) if the model never saw it
     */
    public int biomeId(String biomeLabel)
    {
        return biomeIds.getOrDefault(biomeLabel.toUpperCase(Locale.ROOT), fallbackBiomeId);
    }

    /**
     * Whether the model was trained on this biome (otherwise it falls back to UNKNOWN).
     *
     * @param biomeLabel canonical label
     * @return true if the label has its own embedding row
     */
    public boolean knowsBiome(String biomeLabel)
    {
        return biomeIds.containsKey(biomeLabel.toUpperCase(Locale.ROOT));
    }

    /**
     * Resolves a style by name (any case) or by numeric id.
     *
     * @param token what the player typed after {@code style}
     * @return the style id, or empty if the model has no such style
     */
    public OptionalInt resolveStyle(String token)
    {
        Integer byName = styleIds.get(token.toUpperCase(Locale.ROOT));
        if (byName != null) return OptionalInt.of(byName);
        try
        {
            int id = Integer.parseInt(token.trim());
            if (styleIds.containsValue(id)) return OptionalInt.of(id);
        }
        catch (NumberFormatException ignored)
        {
            // not a number either
        }
        return OptionalInt.empty();
    }

    /**
     * Available styles, ordered by id ({@code BASE} first).
     *
     * @return unmodifiable name-to-id view
     */
    public Map<String, Integer> styles()
    {
        return styleIds;
    }

    /**
     * Whether the graph accepts a style id (models exported before styles do not).
     *
     * @return true for style-conditioned models
     */
    public boolean supportsStyles()
    {
        return hasStyleInput;
    }

    /**
     * The model's class vocabulary.
     *
     * @return group id to name mapping
     */
    public GroupMapping groups()
    {
        return groups;
    }

    /**
     * One-line summary for the startup log.
     *
     * @return e.g. {@code z=[1, 8, 4, 16, 4], groups=27, biomes=23, styles=[BASE]}
     */
    public String describe()
    {
        return "z=" + Arrays.toString(zShape) + ", groups=" + groups.size() + ", biomes=" + biomeIds.size()
                + ", styles=" + styleIds.keySet() + (hasStyleInput ? "" : " (graph has no style input)");
    }

    /**
     * Releases the native ONNX session. The shared {@link OrtEnvironment} is a
     * JVM-wide singleton and is deliberately left open.
     *
     * @throws OrtException if ONNX Runtime fails to release the session
     */
    @Override
    public void close() throws OrtException
    {
        session.close();
    }

    // ------------------------------------------------------------------ JSON

    private static Map<Integer, String> readIntKeyed(Path file) throws ModelLoadException
    {
        JsonObject obj = readObject(file);
        Map<Integer, String> out = new HashMap<>();
        try
        {
            for (Map.Entry<String, JsonElement> e : obj.entrySet())
            {
                out.put(Integer.parseInt(e.getKey()), e.getValue().getAsString());
            }
        }
        catch (RuntimeException e)
        {
            throw new ModelLoadException(file.getFileName() + " must look like {\"0\": \"AIR\", ...}: " + e.getMessage(), e);
        }
        if (out.isEmpty()) throw new ModelLoadException(file.getFileName() + " is empty");
        return out;
    }

    private static Map<String, Integer> readNameKeyed(Path file, boolean required) throws ModelLoadException
    {
        if (!required && !Files.isRegularFile(file)) return new HashMap<>();
        JsonObject obj = readObject(file);
        Map<String, Integer> out = new HashMap<>();
        try
        {
            for (Map.Entry<String, JsonElement> e : obj.entrySet())
            {
                int id = e.getValue().getAsInt();
                if (id < 0) throw new IllegalArgumentException("negative id for " + e.getKey());
                out.put(e.getKey(), id);
            }
        }
        catch (RuntimeException e)
        {
            throw new ModelLoadException(file.getFileName() + " must look like {\"NAME\": 0, ...}: " + e.getMessage(), e);
        }
        return out;
    }

    private static JsonObject readObject(Path file) throws ModelLoadException
    {
        if (!Files.isRegularFile(file))
        {
            throw new ModelLoadException("Mapping file not found: " + file
                    + ". It is written next to the .onnx file by the training notebook's export step.");
        }
        try (Reader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8))
        {
            return JsonParser.parseReader(reader).getAsJsonObject();
        }
        catch (IOException | RuntimeException e)
        {
            throw new ModelLoadException("Could not read " + file + ": " + e.getMessage(), e);
        }
    }

    private static Map<String, Integer> upperCaseKeys(Map<String, Integer> in)
    {
        Map<String, Integer> out = new HashMap<>();
        in.forEach((k, v) -> out.put(k.toUpperCase(Locale.ROOT), v));
        return out;
    }

    private static Map<String, Integer> sortedById(Map<String, Integer> in)
    {
        Map<String, Integer> out = new LinkedHashMap<>();
        in.entrySet().stream()
                .sorted(Map.Entry.comparingByValue())
                .forEach(e -> out.put(e.getKey(), e.getValue()));
        return Collections.unmodifiableMap(out);
    }

    /** Graph input shape with dynamic dimensions (batch) pinned to 1. */
    private static long[] staticShape(NodeInfo info) throws ModelLoadException
    {
        if (!(info.getInfo() instanceof TensorInfo tensor))
        {
            throw new ModelLoadException("Graph input '" + info.getName() + "' is not a tensor");
        }
        long[] shape = tensor.getShape().clone();
        for (int i = 0; i < shape.length; i++) if (shape[i] <= 0) shape[i] = 1;
        return shape;
    }

    private static void closeQuietly(OrtSession session)
    {
        try
        {
            session.close();
        }
        catch (OrtException ignored)
        {
            // already failing; the original error is more useful
        }
    }
}
