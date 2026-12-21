package dev.starling.mobile.engine

/**
 * Bounds each on-device engine call the way the serving layer bounds its
 * parakeet calls: audio longer than 30 s goes through overlapping windows
 * (a 30 s step with 2 s of right context, the geometry of
 * python-research-final:src/starling/parakeet/chunking.py) because one full-attention encoder pass
 * over an unbounded clip scales quadratically in length. The C API returns
 * text per call, so the duplicated overlap is deduplicated at the word level
 * like the serving layer's stitch_words (python-research-final:src/starling/stream_chunk.py).
 */
object ChunkedTranscription {
    /** One bounded engine call: [start] in samples and its [length] in samples. */
    data class Window(val start: Int, val length: Int) {
        val endExclusive: Int get() = start + length
    }

    const val CHUNK_SECONDS = 30.0
    const val OVERLAP_SECONDS = 2.0
    const val DEFAULT_SAMPLE_RATE = 16_000

    /**
     * Windows of at most [windowSeconds] of audio overlapping by
     * [OVERLAP_SECONDS] (default: [CHUNK_SECONDS] + [OVERLAP_SECONDS], stepped
     * by [CHUNK_SECONDS]), covering [totalSamples] contiguously. Audio that
     * fits one window yields that single window (byte-exact single-shot path,
     * like the server); the final window may be shorter and nothing is padded.
     */
    fun planWindows(
        totalSamples: Int,
        sampleRate: Int = DEFAULT_SAMPLE_RATE,
        windowSeconds: Double = CHUNK_SECONDS + OVERLAP_SECONDS,
    ): List<Window> {
        require(sampleRate > 0) { "sampleRate must be positive" }
        require(windowSeconds > OVERLAP_SECONDS) { "windowSeconds must exceed the overlap" }
        if (totalSamples <= 0) return emptyList()
        val window = Math.round(windowSeconds * sampleRate).toInt()
        val step = Math.round((windowSeconds - OVERLAP_SECONDS) * sampleRate).toInt()
        val windows = ArrayList<Window>()
        var start = 0
        while (start < totalSamples) {
            val end = minOf(start + window, totalSamples)
            windows.add(Window(start, end - start))
            if (end >= totalSamples) break
            start += step
        }
        return windows
    }

    /**
     * Joins per-window transcripts into one text: the last words of each
     * text are matched against the first words of the next (they transcribed
     * the same 2 s of audio) and the duplicate copy is dropped.
     */
    fun joinTexts(texts: List<String>): String {
        var committed: List<String> = emptyList()
        for (text in texts) {
            val words = text.trim().split(WHITESPACE).filter { it.isNotEmpty() }
            committed = stitchWords(committed, words)
        }
        return committed.joinToString(" ")
    }

    // Overlap alignment scores (issue #357; kStitch* in cpp/serve/stream_session.cpp).
    // The empty alignment scores 0; two matched words at the very edges score 4,
    // three matches around four unmatched committed words score 2 (rejected).
    private const val STITCH_MATCH = 2
    private const val STITCH_MISMATCH = -1
    private const val STITCH_GAP = -1
    private const val STITCH_MIN_SCORE = 3

    /**
     * Appends [newWords] to [committedWords], deduplicating the words their
     * overlapping regions share. Port of the serving layer's `stitch_words`
     * (issue #357 in `cpp/serve/stream_session.cpp`): semi-global alignment of
     * a suffix of `committedWords.takeLast(maxOverlap)` against a prefix of
     * `newWords.take(maxHead)` so repeated phrases far from the boundary or
     * spanning it never splice across the interior and delete spoken words.
     *
     * Normalized keys ignore punctuation and case; empty keys (pure
     * punctuation) never match (issue #118). Without a boundary alignment
     * scoring at least [STITCH_MIN_SCORE] the two sides are concatenated — a
     * duplicated word reads better than a dropped one for dictation.
     */
    fun stitchWords(
        committedWords: List<String>,
        newWords: List<String>,
        maxOverlap: Int = 24,
        maxHead: Int = -1,
        expectedOverlap: Double = -1.0,
    ): List<String> {
        val (keep, skip) = stitchCut(committedWords, newWords, maxOverlap, maxHead, expectedOverlap)
        return committedWords.take(keep) + newWords.drop(skip)
    }

    /**
     * Returns `(keep, skip)`: keep `committedWords.take(keep)` and append
     * `newWords.drop(skip)`. Faithful port of `stitch_cut` in
     * `cpp/serve/stream_session.cpp`.
     */
    fun stitchCut(
        committedWords: List<String>,
        newWords: List<String>,
        maxOverlap: Int = 24,
        maxHead: Int = -1,
        expectedOverlap: Double = -1.0,
    ): Pair<Int, Int> {
        val concatenated = committedWords.size
        if (committedWords.isEmpty() || newWords.isEmpty()) return concatenated to 0

        val tailStart = maxOf(0, committedWords.size - maxOverlap)
        val headEnd = minOf(if (maxHead < 0) maxOverlap else maxHead, newWords.size)
        val a = Array(committedWords.size - tailStart) { i -> normalizeWord(committedWords[tailStart + i]) }
        val b = Array(headEnd) { i -> normalizeWord(newWords[i]) }
        val n = a.size
        val m = b.size
        fun same(i: Int, j: Int): Boolean = a[i].isNotEmpty() && a[i] == b[j]

        // d[i][j]: best score of aligning a[i0, i) (any i0 <= i) with b[0, j).
        val d = Array(n + 1) { IntArray(m + 1) }
        for (j in 1..m) d[0][j] = d[0][j - 1] + STITCH_GAP
        for (i in 1..n) {
            for (j in 1..m) {
                val diag = d[i - 1][j - 1] + if (same(i - 1, j - 1)) STITCH_MATCH else STITCH_MISMATCH
                d[i][j] = maxOf(diag, d[i - 1][j] + STITCH_GAP, d[i][j - 1] + STITCH_GAP)
            }
        }

        // The suffix runs to the end of the tail; the prefix may end anywhere
        // (the smallest end column wins a tie).
        var bestJ = 0
        var best = 0
        for (j in 1..m) {
            if (d[n][j] > best) {
                best = d[n][j]
                bestJ = j
            }
        }
        if (best < STITCH_MIN_SCORE) return concatenated to 0

        var pairs = ArrayList<Pair<Int, Int>>()
        var i = n
        var j = bestJ
        while (i > 0 && j > 0) {
            val eq = same(i - 1, j - 1)
            val diagScore = d[i - 1][j - 1] + if (eq) STITCH_MATCH else STITCH_MISMATCH
            if (d[i][j] == diagScore) {
                if (eq) pairs.add((i - 1) to (j - 1))
                i--
                j--
            } else if (d[i][j] == d[i - 1][j] + STITCH_GAP) {
                i--
            } else {
                j--
            }
        }
        pairs.reverse()
        if (pairs.isEmpty()) return concatenated to 0

        // The alignment covers tail rows i..n-1.
        val length = n - i
        if (expectedOverlap >= 0.0 && length > expectedOverlap) {
            // Over committed words with a period, every matched pair also
            // matches one period further on: shift by k periods so the
            // overlap length stays closest to the estimate while keeping at
            // least one matched pair (smallest k on a tie).
            var period = 0
            for (p in 1..(length / 2)) {
                var periodic = true
                for (k in 0 until (length - p)) {
                    if (a[i + k] != a[i + k + p]) {
                        periodic = false
                        break
                    }
                }
                if (periodic) {
                    period = p
                    break
                }
            }
            if (period > 0) {
                var bestK = 0
                for (k in 1..((length - 1) / period)) {
                    if (pairs[0].first + k * period < n &&
                        kotlin.math.abs(length - k * period - expectedOverlap) <
                        kotlin.math.abs(length - bestK * period - expectedOverlap)
                    ) {
                        bestK = k
                    }
                }
                val moved = ArrayList<Pair<Int, Int>>(pairs.size)
                for ((r, c) in pairs) {
                    if (r + bestK * period < n) moved.add((r + bestK * period) to c)
                }
                pairs = moved
            }
        }
        val (ci, cj) = pairs[(pairs.size - 1) / 2]
        return (tailStart + ci + 1) to (cj + 1)
    }

    /** Lowercase, punctuation stripped — for overlap matching only. */
    private fun normalizeWord(word: String): String =
        WORD_NOISE.replace(word.lowercase(), "")

    private val WHITESPACE = Regex("\\s+")

    /** Python `\w` (Unicode letters, digits, underscore) plus apostrophes. */
    private val WORD_NOISE = Regex("[^\\p{L}\\p{N}_']+")
}
