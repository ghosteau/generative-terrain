package com.ghosteau.generativeterrain.model;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.OptionalInt;

/**
 * The model's class vocabulary: group id {@literal <->} group name
 * ({@code 0 -> AIR}, {@code 1 -> STONE}, ...).
 *
 * <p>Loaded from {@code block_group_mapping.json}, which the Python export writes
 * from {@code gt_terrain.blocks.BlockGrouping}. Ids need not be contiguous;
 * unknown ids resolve to {@code null} names and are handled by the callers.
 */
public final class GroupMapping
{
    private final String[] names;
    private final Map<String, Integer> ids;

    /**
     * Builds a mapping from {@code {id: name}} pairs.
     *
     * @param idToName group id to group name; must be non-empty with non-negative ids
     * @throws IllegalArgumentException if the map is empty or has a negative id
     */
    public GroupMapping(Map<Integer, String> idToName)
    {
        if (idToName.isEmpty())
        {
            throw new IllegalArgumentException("Block group mapping is empty");
        }
        int maxId = Collections.max(idToName.keySet());
        if (Collections.min(idToName.keySet()) < 0)
        {
            throw new IllegalArgumentException("Block group ids must be non-negative");
        }
        this.names = new String[maxId + 1];
        Map<String, Integer> byName = new HashMap<>();
        for (Map.Entry<Integer, String> e : idToName.entrySet())
        {
            names[e.getKey()] = e.getValue();
            byName.put(e.getValue(), e.getKey());
        }
        this.ids = Map.copyOf(byName);
    }

    /**
     * Number of id slots (highest id + 1).
     *
     * @return size of the id space
     */
    public int size()
    {
        return names.length;
    }

    /**
     * Name of a group id.
     *
     * @param id group id
     * @return the group name, or {@code null} if the id is unmapped
     */
    public String name(int id)
    {
        return (id >= 0 && id < names.length) ? names[id] : null;
    }

    /**
     * Id of a group name.
     *
     * @param name group name, e.g. {@code "STONE"}
     * @return the id, or empty if the model has no such group
     */
    public OptionalInt id(String name)
    {
        Integer id = ids.get(name);
        return id == null ? OptionalInt.empty() : OptionalInt.of(id);
    }
}
