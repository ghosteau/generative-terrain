package com.ghosteau.generativeterrain.export;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ExportPathsTest
{
    private final Path root = Path.of("build-test-root").toAbsolutePath().normalize();
    private final ExportPaths paths = new ExportPaths(root);

    @Test
    void keepsTheExistingWorkflowWorking()
    {
        // What the dataset was collected with: /setdatapath block_dataset/cluster1.csv
        assertEquals("block_dataset/cluster1", ExportPaths.normalizePrefix("block_dataset/cluster1.csv"));
        assertEquals(root.resolve("block_dataset/cluster1_-100_-1.csv"),
                paths.chunkFile("block_dataset/cluster1", "", -100, -1));
        assertEquals(root.resolve("block_dataset/cluster1_TAIGA_3_4.csv"),
                paths.chunkFile("block_dataset/cluster1", "TAIGA", 3, 4));
    }

    @Test
    void acceptsBackslashesAndUpperCaseExtension()
    {
        assertEquals("data/forest/run2", ExportPaths.normalizePrefix("data\\forest\\run2.CSV"));
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "../escape", "a/../../b", "..", ".", "./x", "a/./b",
            "/etc/passwd", "C:/Windows/x", "c:relative", "\\\\server\\share\\x",
            "a//b", "a/", ".hidden", "has space", "semi;colon", "star*", "ünïcode",
            "NUL", "con.txt", "folder/COM1/x", "", "   ",
            "1/2/3/4/5/6/7/8/9"})
    void rejectsAnythingThatCouldLeaveTheRoot(String raw)
    {
        assertThrows(IllegalArgumentException.class, () -> ExportPaths.normalizePrefix(raw));
    }

    @Test
    void chunkFileAlwaysStaysUnderRoot()
    {
        Path file = paths.chunkFile("deep/folder/name", "../../../evil", 1, 2);
        assertTrue(file.startsWith(root), file.toString());
        // "../../../evil" -> nine '_' (one per '.' and '/'), plus the separator before the tag.
        assertEquals("name" + "_".repeat(10) + "evil_1_2.csv", file.getFileName().toString());
    }

    @Test
    void sanitizesTags()
    {
        assertEquals("TERRALITH_ALPINE_GROVE", ExportPaths.sanitizeTag("TERRALITH:ALPINE_GROVE"));
        assertEquals("______etc_passwd", ExportPaths.sanitizeTag("../../etc/passwd"));
        assertEquals("", ExportPaths.sanitizeTag(null));
        assertEquals(64, ExportPaths.sanitizeTag("x".repeat(200)).length());
    }

    @Test
    void folderOfReportsTheTargetDirectory()
    {
        assertEquals(root.resolve("block_dataset"), paths.folderOf("block_dataset/cluster1"));
        assertEquals(root, paths.folderOf("cluster1"));
    }
}
