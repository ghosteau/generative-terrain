/**
 * Dataset collection: turning live chunks into training CSVs.
 *
 * <ul>
 *   <li>{@link com.ghosteau.generativeterrain.export.ChunkCsvWriter}: the CSV
 *       schema and a streaming, crash-safe writer that works from snapshots;</li>
 *   <li>{@link com.ghosteau.generativeterrain.export.ExportJobs}: paced,
 *       cancellable, one-per-player jobs that search outward
 *       ({@link com.ghosteau.generativeterrain.export.RingOrder}) and export
 *       matching chunks;</li>
 *   <li>{@link com.ghosteau.generativeterrain.export.ExportPaths} and
 *       {@link com.ghosteau.generativeterrain.export.ExportSettings}: where files
 *       may be written, confined to an admin-chosen root.</li>
 * </ul>
 */
package com.ghosteau.generativeterrain.export;
