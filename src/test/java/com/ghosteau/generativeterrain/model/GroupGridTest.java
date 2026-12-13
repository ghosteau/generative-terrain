package com.ghosteau.generativeterrain.model;

import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GroupGridTest
{
    @Test
    void flatIndexMatchesOnnxRowMajorLayout()
    {
        // logits[0, c, x, y, z] lives at c*S + (x*Y + y)*Z + z; the grid must use the same spatial order.
        GroupGrid g = new GroupGrid(16, 384, 16, -64);
        assertEquals(0, g.index(0, 0, 0));
        assertEquals(1, g.index(0, 0, 1));
        assertEquals(16, g.index(0, 1, 0));
        assertEquals(384 * 16, g.index(1, 0, 0));
        assertEquals(g.volume() - 1, g.index(15, 383, 15));
    }

    @Test
    void boundsAndValidation()
    {
        GroupGrid g = new GroupGrid(2, 3, 4, 0);
        assertTrue(g.inBounds(1, 2, 3));
        assertFalse(g.inBounds(2, 0, 0));
        assertFalse(g.inBounds(0, -1, 0));
        assertThrows(IllegalArgumentException.class, () -> new GroupGrid(0, 1, 1, 0));
    }

    @Test
    void mappingHandlesGapsAndUnknownIds()
    {
        GroupMapping m = new GroupMapping(Map.of(0, "AIR", 2, "STONE"));
        assertEquals(3, m.size());
        assertNull(m.name(1));
        assertNull(m.name(99));
        assertEquals(2, m.id("STONE").getAsInt());
        assertTrue(m.id("LAVA").isEmpty());
        assertThrows(IllegalArgumentException.class, () -> new GroupMapping(Map.of()));
    }
}
