package io.github.sharvenrane.seeanything.core

/** Just enough JSON to read the CLIP vocab ({"token": id, ...}) without android.jar in unit tests. */
object MiniJson {
    fun parseStringIntMap(s: String): Map<String, Int> {
        val out = HashMap<String, Int>(50000)
        var i = skipWs(s, 0)
        require(i < s.length && s[i] == '{') { "expected an object" }
        i++
        while (true) {
            i = skipWs(s, i)
            if (s[i] == '}') return out
            val (key, j) = readString(s, i)
            i = skipWs(s, j)
            require(s[i] == ':') { "expected ':' at $i" }
            i = skipWs(s, i + 1)
            var k = i
            if (s[k] == '-') k++
            while (k < s.length && s[k].isDigit()) k++
            out[key] = s.substring(i, k).toInt()
            i = skipWs(s, k)
            when (s[i]) {
                ',' -> i++
                '}' -> return out
                else -> error("expected ',' or '}' at $i")
            }
        }
    }

    private fun skipWs(s: String, start: Int): Int {
        var i = start
        while (i < s.length && s[i].isWhitespace()) i++
        return i
    }

    private fun readString(s: String, start: Int): Pair<String, Int> {
        require(s[start] == '"') { "expected a string at $start" }
        val sb = StringBuilder()
        var i = start + 1
        while (true) {
            val c = s[i]
            when (c) {
                '"' -> return Pair(sb.toString(), i + 1)
                '\\' -> {
                    val e = s[i + 1]
                    when (e) {
                        '"' -> sb.append('"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            sb.append(s.substring(i + 2, i + 6).toInt(16).toChar())
                            i += 4
                        }
                        else -> error("bad escape \\$e")
                    }
                    i += 2
                }
                else -> {
                    sb.append(c)
                    i++
                }
            }
        }
    }
}
