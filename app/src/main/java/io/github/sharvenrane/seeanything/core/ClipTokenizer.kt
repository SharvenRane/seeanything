package io.github.sharvenrane.seeanything.core

/**
 * CLIP byte level BPE tokenizer (the one OWL-ViT's text tower was trained with), so any word
 * typed at runtime becomes input ids on the phone. Mirrors openai/CLIP simple_tokenizer.py and
 * the Hugging Face CLIPTokenizer: lower case, whitespace collapsed, the CLIP split pattern, byte
 * to unicode mapping, BPE merges with the end of word marker.
 *
 * Not reproduced: ftfy text fixing and HTML unescaping. Ordinary typed words are unaffected;
 * unit tests pin the output against ids produced by the Hugging Face tokenizer.
 */
class ClipTokenizer(
    private val encoder: Map<String, Int>,
    merges: List<String>,
    val bosId: Int = 49406,
    val eosId: Int = 49407,
    val padId: Int = 0,
    val maxLen: Int = 16,
) {
    private val ranks: Map<Pair<String, String>, Int>
    private val byteEncoder: Array<String> = bytesToUnicode()
    private val cache = HashMap<String, List<String>>()

    init {
        // CLIP keeps merges[1 : 49152 - 256 - 2 + 1] (line 0 is the "#version" header)
        val body = merges.drop(1).take(49152 - 256 - 2)
        val m = HashMap<Pair<String, String>, Int>(body.size * 2)
        body.forEachIndexed { i, line ->
            val sp = line.indexOf(' ')
            if (sp > 0) m[Pair(line.substring(0, sp), line.substring(sp + 1))] = i
        }
        ranks = m
    }

    /** Token ids without start, end or padding. */
    fun tokens(text: String): List<Int> {
        val clean = WS.replace(text.trim(), " ").lowercase()
        val out = ArrayList<Int>()
        for (m in PAT.findAll(clean)) {
            val piece = m.value
            val sb = StringBuilder()
            for (b in piece.toByteArray(Charsets.UTF_8)) sb.append(byteEncoder[b.toInt() and 0xff])
            for (t in bpe(sb.toString())) {
                out.add(encoder[t] ?: error("token '$t' missing from vocab"))
            }
        }
        return out
    }

    /** Fixed length ids the text tower takes: start, up to maxLen - 2 tokens, end, zero padding. */
    fun encode(text: String): IntArray {
        val t = tokens(text)
        val ids = IntArray(maxLen) { padId }
        ids[0] = bosId
        val n = minOf(t.size, maxLen - 2)
        for (i in 0 until n) ids[1 + i] = t[i]
        ids[1 + n] = eosId
        return ids
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        // split into code points (byte encoder output is all BMP characters)
        var word: MutableList<String> = token.map { it.toString() }.toMutableList()
        word[word.size - 1] = word[word.size - 1] + "</w>"
        if (word.size == 1) {
            cache[token] = word
            return word
        }
        while (true) {
            var best: Pair<String, String>? = null
            var bestRank = Int.MAX_VALUE
            for (i in 0 until word.size - 1) {
                val p = Pair(word[i], word[i + 1])
                val r = ranks[p]
                if (r != null && r < bestRank) {
                    bestRank = r
                    best = p
                }
            }
            if (best == null) break
            val merged = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == best.first && word[i + 1] == best.second) {
                    merged.add(best.first + best.second)
                    i += 2
                } else {
                    merged.add(word[i])
                    i += 1
                }
            }
            word = merged
            if (word.size == 1) break
        }
        cache[token] = word
        return word
    }

    companion object {
        private val WS = Regex("\\s+")
        private val PAT = Regex(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+",
            RegexOption.IGNORE_CASE,
        )

        fun bytesToUnicode(): Array<String> {
            val bs = ArrayList<Int>()
            bs.addAll('!'.code..'~'.code)
            bs.addAll('¡'.code..'¬'.code)
            bs.addAll('®'.code..'ÿ'.code)
            val cs = ArrayList(bs)
            var n = 0
            for (b in 0 until 256) {
                if (b !in bs) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            val out = Array(256) { "" }
            for (i in bs.indices) out[bs[i]] = String(Character.toChars(cs[i]))
            return out
        }

        fun fromText(vocabJson: String, mergesTxt: String, padId: Int = 0, maxLen: Int = 16): ClipTokenizer {
            val vocab = MiniJson.parseStringIntMap(vocabJson)
            return ClipTokenizer(vocab, mergesTxt.split('\n').map { it.trimEnd('\r') }, padId = padId, maxLen = maxLen)
        }

        /** Reads the gzipped vocab.json.gzip and merges.txt.gzip assets (about 0.5 MB instead of 1.6 MB). Not named .gz on purpose: aapt unpacks .gz assets and drops the suffix. */
        fun fromGzip(vocabGz: java.io.InputStream, mergesGz: java.io.InputStream): ClipTokenizer =
            fromText(gunzip(vocabGz), gunzip(mergesGz))

        private fun gunzip(s: java.io.InputStream): String =
            java.util.zip.GZIPInputStream(s).bufferedReader(Charsets.UTF_8).use { it.readText() }
    }
}
