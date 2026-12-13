package com.ghosteau.generativeterrain.model;

import java.util.Arrays;

/**
 * A dense 3-D grid of block-group ids: the model's answer for one chunk.
 *
 * <p>Cells are stored flat in X-major, then Y, then Z order:
 * {@code index = (x * sizeY + y) * sizeZ + z}. That is exactly the memory layout
 * of the spatial dimensions of the decoder's {@code [1, C, X, Y, Z]} logits, so
 * {@link TerrainModel} can argmax straight into {@link #cells()} without any
 * reshaping, and a single {@code int[]} is far lighter than the thousands of tiny
 * arrays an {@code int[16][384][16]} allocates.
 *
 * <p>Y coordinates on this class are <b>local</b> ({@code 0 .. sizeY-1}); world Y
 * is {@code localY + minY}.
 */
public final class GroupGrid
{
    private final int sizeX;
    private final int sizeY;
    private final int sizeZ;
    private final int minY;
    private final int[] cells;

    /**
     * Creates a grid filled with group id 0.
     *
     * @param sizeX extent along X (16 for a chunk)
     * @param sizeY extent along Y (384 for the overworld)
     * @param sizeZ extent along Z (16 for a chunk)
     * @param minY  world Y of local layer 0
     * @throws IllegalArgumentException if any extent is not positive
     */
    public GroupGrid(int sizeX, int sizeY, int sizeZ, int minY)
    {
        if (sizeX <= 0 || sizeY <= 0 || sizeZ <= 0)
        {
            throw new IllegalArgumentException("Grid extents must be positive: " + sizeX + "x" + sizeY + "x" + sizeZ);
        }
        this.sizeX = sizeX;
        this.sizeY = sizeY;
        this.sizeZ = sizeZ;
        this.minY = minY;
        this.cells = new int[Math.multiplyExact(Math.multiplyExact(sizeX, sizeY), sizeZ)];
    }

    /**
     * Extent along X.
     *
     * @return number of cells along X
     */
    public int sizeX() { return sizeX; }

    /**
     * Extent along Y.
     *
     * @return number of Y layers
     */
    public int sizeY() { return sizeY; }

    /**
     * Extent along Z.
     *
     * @return number of cells along Z
     */
    public int sizeZ() { return sizeZ; }

    /**
     * World Y of local layer 0.
     *
     * @return the world Y that local Y 0 maps to
     */
    public int minY() { return minY; }

    /**
     * Total number of cells.
     *
     * @return {@code sizeX * sizeY * sizeZ}
     */
    public int volume() { return cells.length; }

    /**
     * Flat index of a cell.
     *
     * @param x      local X
     * @param localY local Y (0-based)
     * @param z      local Z
     * @return index into the flat cell array
     */
    public int index(int x, int localY, int z)
    {
        return (x * sizeY + localY) * sizeZ + z;
    }

    /**
     * Whether a local coordinate lies inside the grid.
     *
     * @param x      local X
     * @param localY local Y
     * @param z      local Z
     * @return true if all three are in range
     */
    public boolean inBounds(int x, int localY, int z)
    {
        return x >= 0 && x < sizeX && localY >= 0 && localY < sizeY && z >= 0 && z < sizeZ;
    }

    /**
     * Reads a cell.
     *
     * @param x      local X
     * @param localY local Y
     * @param z      local Z
     * @return the group id stored there
     */
    public int get(int x, int localY, int z)
    {
        return cells[index(x, localY, z)];
    }

    /**
     * Writes a cell.
     *
     * @param x       local X
     * @param localY  local Y
     * @param z       local Z
     * @param groupId the group id to store
     */
    public void set(int x, int localY, int z, int groupId)
    {
        cells[index(x, localY, z)] = groupId;
    }

    /**
     * Direct access to the backing array, for tight loops in this package.
     * Mutations are visible through the grid.
     *
     * @return the flat cell array (not a copy)
     */
    int[] cells()
    {
        return cells;
    }

    /**
     * Counts cells holding a given group id (handy for tests and diagnostics).
     *
     * @param groupId the id to count
     * @return number of matching cells
     */
    public int count(int groupId)
    {
        int n = 0;
        for (int c : cells) if (c == groupId) n++;
        return n;
    }

    /**
     * Fills every cell with one group id.
     *
     * @param groupId the id to store everywhere
     */
    public void fill(int groupId)
    {
        Arrays.fill(cells, groupId);
    }
}
