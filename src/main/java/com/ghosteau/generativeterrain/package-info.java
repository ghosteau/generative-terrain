/**
 * GenerativeTerrain: collect Minecraft chunks as training data, and generate
 * new terrain with the trained model (STEVE).
 *
 * <h2>Package map</h2>
 * <ul>
 *   <li>{@link com.ghosteau.generativeterrain.GenerativeTerrain}: plugin entry point;</li>
 *   <li>{@link com.ghosteau.generativeterrain.commands}: thin command executors;</li>
 *   <li>{@link com.ghosteau.generativeterrain.export}: chunk to CSV export, search
 *       jobs, safe output paths;</li>
 *   <li>{@link com.ghosteau.generativeterrain.model}: ONNX inference,
 *       post-processing and group to block expansion;</li>
 *   <li>{@link com.ghosteau.generativeterrain.util}: shared constants and helpers.</li>
 * </ul>
 *
 * <h2>Contracts with the Python side ({@code ml/gt_terrain})</h2>
 * <ul>
 *   <li>CSV schema: {@link com.ghosteau.generativeterrain.export.ChunkCsvWriter#CSV_HEADER};</li>
 *   <li>chunk volume: {@link com.ghosteau.generativeterrain.util.ChunkVolume};</li>
 *   <li>biome labels: {@link com.ghosteau.generativeterrain.util.Biomes};</li>
 *   <li>ONNX inputs/outputs and mapping files:
 *       {@link com.ghosteau.generativeterrain.model.TerrainModel};</li>
 *   <li>post-processing parity with {@code postprocess.py}:
 *       {@link com.ghosteau.generativeterrain.model.TerrainPostProcessor}.</li>
 * </ul>
 */
package com.ghosteau.generativeterrain;
