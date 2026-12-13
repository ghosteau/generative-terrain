package com.ghosteau.generativeterrain.export;

import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Chunk coordinates in a square around a centre, nearest ring first.
 *
 * <p>Ring 0 is the centre; ring {@code r} is the {@code 8r} chunks at Chebyshev
 * distance {@code r}. Searching ring by ring means targeted collection finds the
 * closest matches first and can stop early. Coordinates are computed on demand,
 * so memory stays constant however large the radius.
 */
public final class RingOrder implements Iterator<ChunkPos>
{
    private final int centerX;
    private final int centerZ;
    private final int radius;
    private int ring = 0;
    private int step = 0;

    /**
     * Creates the iterator.
     *
     * @param centerX centre chunk X
     * @param centerZ centre chunk Z
     * @param radius  last ring to visit (0 = just the centre)
     * @throws IllegalArgumentException if radius is negative
     */
    public RingOrder(int centerX, int centerZ, int radius)
    {
        if (radius < 0) throw new IllegalArgumentException("radius must be >= 0");
        this.centerX = centerX;
        this.centerZ = centerZ;
        this.radius = radius;
    }

    /**
     * Number of chunks visited for a radius: {@code (2r + 1)^2}.
     *
     * @param radius ring radius
     * @return total coordinates the iterator yields
     */
    public static int size(int radius)
    {
        int side = 2 * radius + 1;
        return side * side;
    }

    @Override
    public boolean hasNext()
    {
        return ring <= radius;
    }

    @Override
    public ChunkPos next()
    {
        if (!hasNext()) throw new NoSuchElementException();
        if (ring == 0)
        {
            ring = 1;
            return new ChunkPos(centerX, centerZ);
        }

        // Walk the ring's four sides; each side owns 2r cells and excludes its last corner.
        int r = ring;
        int side = step / (2 * r);
        int t = step % (2 * r);
        int dx;
        int dz;
        switch (side)
        {
            case 0 -> { dx = -r + t; dz = -r; }   // north edge, west -> east
            case 1 -> { dx = r;      dz = -r + t; } // east edge, north -> south
            case 2 -> { dx = r - t;  dz = r; }    // south edge, east -> west
            default -> { dx = -r;    dz = r - t; } // west edge, south -> north
        }
        if (++step == 8 * r)
        {
            ring++;
            step = 0;
        }
        return new ChunkPos(centerX + dx, centerZ + dz);
    }
}
