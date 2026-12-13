package com.ghosteau.generativeterrain.export;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.HashSet;
import java.util.NoSuchElementException;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RingOrderTest
{
    @ParameterizedTest
    @ValueSource(ints = {0, 1, 2, 5, 32})
    void coversTheWholeSquareExactlyOnceNearestFirst(int radius)
    {
        int cx = 7;
        int cz = -3;
        RingOrder order = new RingOrder(cx, cz, radius);
        Set<ChunkPos> seen = new HashSet<>();
        int lastRing = 0;
        while (order.hasNext())
        {
            ChunkPos p = order.next();
            int ring = Math.max(Math.abs(p.x() - cx), Math.abs(p.z() - cz));
            assertTrue(ring >= lastRing, "rings must not go back inwards");
            assertTrue(ring <= radius);
            assertTrue(seen.add(p), "duplicate " + p);
            lastRing = ring;
        }
        assertEquals(RingOrder.size(radius), seen.size());
    }

    @Test
    void startsAtTheCentreAndThenStops()
    {
        RingOrder order = new RingOrder(4, 4, 0);
        assertEquals(new ChunkPos(4, 4), order.next());
        assertFalse(order.hasNext());
        assertThrows(NoSuchElementException.class, order::next);
    }

    @Test
    void rejectsNegativeRadius()
    {
        assertThrows(IllegalArgumentException.class, () -> new RingOrder(0, 0, -1));
    }
}
