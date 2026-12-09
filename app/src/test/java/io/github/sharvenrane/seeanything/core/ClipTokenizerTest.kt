package io.github.sharvenrane.seeanything.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ClipTokenizerTest {
    private fun res(path: String): String =
        requireNotNull(javaClass.getResourceAsStream(path)) { "missing test resource $path" }.bufferedReader(Charsets.UTF_8).readText()

    private fun stream(path: String) = requireNotNull(javaClass.getResourceAsStream(path)) { "missing test resource $path" }

    private val tok by lazy { ClipTokenizer.fromGzip(stream("/tokenizer/vocab.json.gzip"), stream("/tokenizer/merges.txt.gzip")) }

    @Test
    fun matchesHuggingFaceIdsForEveryGoldenText() {
        val lines = res("/tokenizer_golden.tsv").split('\n').filter { it.isNotBlank() }
        assert(lines.size >= 30) { "golden file too small: ${lines.size}" }
        val failures = ArrayList<String>()
        for (line in lines) {
            val (text, ids) = line.split('\t')
            val want = ids.trim().split(' ').map { it.toInt() }.toIntArray()
            val got = tok.encode(text)
            if (!want.contentEquals(got)) failures.add("'$text': want ${want.toList()} got ${got.toList()}")
        }
        assertEquals(failures.joinToString("\n"), 0, failures.size)
    }

    @Test
    fun fixedLengthWithStartEndAndPadding() {
        val ids = tok.encode("cup")
        assertEquals(16, ids.size)
        assertEquals(49406, ids[0])
        assertEquals(49407, ids[2])
        assertArrayEquals(IntArray(13), ids.copyOfRange(3, 16))
    }

    @Test
    fun longTextIsTruncatedButKeepsTheEndToken() {
        val ids = tok.encode((1..40).joinToString(" ") { "word" })
        assertEquals(49406, ids[0])
        assertEquals(49407, ids[15])
    }

    @Test
    fun caseAndWhitespaceDoNotMatter() {
        assertArrayEquals(tok.encode("red cup"), tok.encode("  RED   Cup "))
    }

    @Test
    fun emptyTextIsStartThenEnd() {
        val ids = tok.encode("")
        assertEquals(49406, ids[0])
        assertEquals(49407, ids[1])
    }

    @Test
    fun byteEncoderIsABijectionOver256Bytes() {
        val m = ClipTokenizer.bytesToUnicode()
        assertEquals(256, m.toSet().size)
        assertEquals("!", m['!'.code])
        assertEquals("Ġ", m[' '.code]) // space maps to U+0120, as in GPT-2 / CLIP
    }
}
