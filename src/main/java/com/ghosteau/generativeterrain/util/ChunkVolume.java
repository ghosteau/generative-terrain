package com.ghosteau.generativeterrain.util;

/**
 * The fixed voxel volume that the dataset and the model both describe: one chunk
 * column, 16 x 384 x 16 blocks, covering overworld heights {@value #MIN_Y} to
 * {@value #MAX_Y}.
 *
 * <p>These numbers are part of the data contract with the Python pipeline
 * ({@code gt_terrain.config.Config.min_y} and the CSV schema) and with the
 * exported ONNX decoder, whose output is {@code [1, classes, 16, 384, 16]}.
 * Change them only together with the training code.
 */
public final class ChunkVolume
{
    /** Width of a chunk along X, in blocks. */
    public static final int SIZE_X = 16;

    /** Depth of a chunk along Z, in blocks. */
    public static final int SIZE_Z = 16;

    /** Lowest world Y included in the volume (vanilla overworld floor). */
    public static final int MIN_Y = -64;

    /** Highest world Y included in the volume (vanilla overworld build limit - 1). */
    public static final int MAX_Y = 319;

    /** Number of Y layers in the volume ({@value}). */
    public static final int HEIGHT = MAX_Y - MIN_Y + 1;

    /** Total voxels in one chunk volume ({@value}). */
    public static final int VOXELS = SIZE_X * HEIGHT * SIZE_Z;

    private ChunkVolume() { }
}
