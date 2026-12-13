/**
 * Everything between "a biome label" and "a block for every voxel".
 *
 * <p>The pipeline for one chunk is:
 * <ol>
 *   <li>{@link com.ghosteau.generativeterrain.model.TerrainModel#generate}: sample a
 *       latent, run the ONNX decoder (STEVE) once, argmax to a
 *       {@link com.ghosteau.generativeterrain.model.GroupGrid} of block groups;</li>
 *   <li>{@link com.ghosteau.generativeterrain.model.TerrainPostProcessor#process}:
 *       despeckle, fill pinholes, scatter ores (mirrors {@code postprocess.py});</li>
 *   <li>{@link com.ghosteau.generativeterrain.model.BlockPalette#expand}: pick
 *       concrete blocks (log vs leaves, deepslate ores, grass vs seagrass).</li>
 * </ol>
 * None of these touch the world, so all three run off the main thread. Only
 * placing the resulting blocks happens on it.
 */
package com.ghosteau.generativeterrain.model;
