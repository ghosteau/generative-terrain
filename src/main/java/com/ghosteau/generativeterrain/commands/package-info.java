/**
 * The plugin's in-game commands. Each executor parses arguments and delegates;
 * the work itself lives in {@link com.ghosteau.generativeterrain.export} (dataset
 * collection) and {@link com.ghosteau.generativeterrain.model} (generation).
 *
 * <table>
 *   <caption>Commands</caption>
 *   <tr><th>Command</th><th>Executor</th></tr>
 *   <tr><td>{@code /setdatapath [prefix]}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.SetDataPathCommand}</td></tr>
 *   <tr><td>{@code /grabchunkdata}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.GrabChunkDataCommand}</td></tr>
 *   <tr><td>{@code /grabchunkarea [radius]}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.GrabChunkAreaCommand}</td></tr>
 *   <tr><td>{@code /grabbiome <biome> [count] [radius]}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.GrabBiomeCommand}</td></tr>
 *   <tr><td>{@code /grabblock <block> [count] [radius] [min]}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.GrabBlockCommand}</td></tr>
 *   <tr><td>{@code /generateterrain [x z] [style s] [seed n]}</td>
 *       <td>{@link com.ghosteau.generativeterrain.commands.GenerateTerrainCommand}</td></tr>
 * </table>
 *
 * <p>All export commands accept {@code cancel} as their first argument.
 */
package com.ghosteau.generativeterrain.commands;
