package com.ghosteau.generativeterrain.export;

/**
 * A chunk coordinate pair.
 *
 * @param x chunk X (block X divided by 16)
 * @param z chunk Z (block Z divided by 16)
 */
public record ChunkPos(int x, int z) { }
