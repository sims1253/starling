package dev.starling.mobile.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ChunkedTranscriptionTest {
    private val sampleRate = 16_000

    @Test
    fun audioWithinOneWindowYieldsASingleShotWindow() {
        val short = ChunkedTranscription.planWindows(30 * sampleRate, sampleRate)
        assertEquals(listOf(ChunkedTranscription.Window(0, 30 * sampleRate)), short)

        // A window is chunk + overlap: still one call, its natural length.
        val exactlyWindow = ChunkedTranscription.planWindows(32 * sampleRate, sampleRate)
        assertEquals(listOf(ChunkedTranscription.Window(0, 32 * sampleRate)), exactlyWindow)
    }

    @Test
    fun longAudioUsesThirtySecondStepsWithTwoSecondOverlap() {
        val total = 1_000_000
        val windows = ChunkedTranscription.planWindows(total, sampleRate)

        assertEquals(
            listOf(
                ChunkedTranscription.Window(0, 32 * sampleRate),
                ChunkedTranscription.Window(30 * sampleRate, 32 * sampleRate),
                ChunkedTranscription.Window(60 * sampleRate, total - 60 * sampleRate),
            ),
            windows,
        )
        // Every engine call stays bounded; adjacent windows overlap by 2 s.
        assertTrue(windows.all { it.length <= 32 * sampleRate })
        for (index in 1 until windows.size) {
            assertEquals(2 * sampleRate, windows[index - 1].endExclusive - windows[index].start)
        }
        // The windows start at zero and end at the audio's end, with no gaps.
        assertEquals(0, windows.first().start)
        assertEquals(total, windows.last().endExclusive)
    }

    @Test
    fun shorterWindowsKeepTheTwoSecondOverlap() {
        val total = 70 * sampleRate
        val windows = ChunkedTranscription.planWindows(total, sampleRate, windowSeconds = 30.0)

        assertEquals(
            listOf(
                ChunkedTranscription.Window(0, 30 * sampleRate),
                ChunkedTranscription.Window(28 * sampleRate, 30 * sampleRate),
                ChunkedTranscription.Window(56 * sampleRate, 14 * sampleRate),
            ),
            windows,
        )
    }

    @Test
    fun boundaryWordsTranscribedTwiceAppearOnce() {
        val first = "the quick brown fox jumps over"
        val second = "jumps over the lazy dog today"
        val third = "dog today and keeps going"

        val joined = ChunkedTranscription.joinTexts(listOf(first, second, third))

        assertEquals("the quick brown fox jumps over the lazy dog today and keeps going", joined)
    }

    @Test
    fun punctuationAndCaseDoNotBlockOverlapMatching() {
        val joined = ChunkedTranscription.joinTexts(
            listOf("He said, \"Hello there!\"", "hello there, and waved back"),
        )

        // Midpoint cut (#357) keeps the first half of the overlap from committed
        // and the second half from the new window, avoiding cut-off edge tokens.
        assertEquals("He said, \"Hello there, and waved back", joined)
    }

    @Test
    fun disjointTextsAreConcatenatedNotDropped() {
        val joined = ChunkedTranscription.joinTexts(listOf("first chunk ends abruptly", "second chunk begins anew"))

        assertEquals("first chunk ends abruptly second chunk begins anew", joined)
    }

    @Test
    fun whitespaceIsCollapsedWhenJoining() {
        val joined = ChunkedTranscription.joinTexts(
            listOf("  spaced   out   ", "\n\nnoise\tthen words  "),
        )

        assertEquals("spaced out noise then words", joined)
    }

    @Test
    fun stitchingEmptySidesKeepsTheOther() {
        assertTrue(ChunkedTranscription.stitchWords(emptyList(), listOf("a", "b")) == listOf("a", "b"))
        assertTrue(ChunkedTranscription.stitchWords(listOf("a", "b"), emptyList()) == listOf("a", "b"))
        assertEquals("", ChunkedTranscription.joinTexts(listOf("   ", "")))
    }

    @Test
    fun aSingleRunOfOneWordIsNotTreatedAsOverlap() {
        // minMatch = 2: "once" matches once, which must not be deduplicated.
        val joined = ChunkedTranscription.joinTexts(
            listOf("I saw it once", "once more please"),
        )

        assertEquals("I saw it once once more please", joined)
    }

    // ---- empty-key guard (issue #118 defense, ported for B07) ---------------
    // Words that normalize to "" (pure punctuation) must never participate in
    // an overlap match: runs of empty keys would satisfy minMatch=2 with no
    // shared lexical word and splice unrelated halves together, dropping
    // words on both sides. Shared fixture corpus with the C++ port
    // (cpp/tests/stream_session_test.cpp) and the original Python reference
    // (python-research-final:tests/test_stream_chunk.py); keep the Kotlin and
    // C++ copies in lockstep.

    @Test
    fun punctuationOnlyBoundaryNeverSplicesUnrelatedTexts() {
        // The B07 reproduction: "—" and "..." normalize to "", two empty
        // matches satisfied minMatch=2 and produced "alpha — — agree",
        // silently dropping the negation "never" and the word "beta".
        val joined = ChunkedTranscription.joinTexts(
            listOf("alpha — — never", "beta ... ... agree"),
        )

        assertEquals("alpha — — never beta ... ... agree", joined)
    }

    @Test
    fun emptyKeysSharedFixtureNeverMatch() {
        // Byte-mirror of the Python/C++ shared fixture test_stitch_empty_keys_never_match.
        val out = ChunkedTranscription.stitchWords(
            listOf("--", ";;"),
            listOf("..", ",,", "word"),
        )

        assertEquals(listOf("--", ";;", "..", ",,", "word"), out)
    }

    @Test
    fun unicodePunctuationNeverMatches() {
        // Unicode punctuation (guillemets, ellipsis, em dash, inverted
        // question mark) normalizes to "" exactly like ASCII punctuation.
        val out = ChunkedTranscription.stitchWords(
            listOf("end", "„", "…", "—"),
            listOf("—", "…", "¿", "start"),
        )

        assertEquals(listOf("end", "„", "…", "—", "—", "…", "¿", "start"), out)
    }

    @Test
    fun longRunsOfPunctuationNeverMatch() {
        val tail = listOf("a") + List(5) { "." }
        val head = List(5) { "." } + listOf("b")

        assertEquals(tail + head, ChunkedTranscription.stitchWords(tail, head))
    }

    @Test
    fun repeatedRealWordsStillDedupeAsGenuineOverlap() {
        // Repeated real words are a genuine lexical overlap and still dedupe.
        val out = ChunkedTranscription.stitchWords(
            listOf("I", "said", "the", "the"),
            listOf("the", "the", "end"),
        )

        assertEquals(listOf("I", "said", "the", "the", "end"), out)
    }

    @Test
    fun genuineOverlapAdjacentToEmptyKeysStillDedupes() {
        // The guard must not overreach: empty keys sit right next to a real
        // two-word overlap, which still has to dedupe.
        val out = ChunkedTranscription.stitchWords(
            listOf("never", "—", "—", "cross", "roads"),
            listOf("cross", "roads", "ahead"),
        )

        assertEquals(listOf("never", "—", "—", "cross", "roads", "ahead"), out)
    }

    @Test
    fun nonAsciiSharedFixturesSurviveAndDedupe() {
        // Byte-mirrors of the Python/C++ shared fixtures (issue #118): the C++
        // port regressed on exactly these before it became UTF-8 aware.
        // Kotlin's \p{L} is Unicode-aware, so these pin cross-language parity
        // rather than reproduce a desktop bug.
        assertEquals(
            listOf("привет", "мир", "совсем", "другое"),
            ChunkedTranscription.stitchWords(listOf("привет", "мир"), listOf("совсем", "другое")),
        )
        assertEquals(
            listOf("你好", "世界", "再见", "朋友"),
            ChunkedTranscription.stitchWords(listOf("你好", "世界"), listOf("再见", "朋友")),
        )
        assertEquals(
            listOf("привет", "мир", "тут", "ок"),
            ChunkedTranscription.stitchWords(listOf("привет", "мир", "тут"), listOf("мир", "тут", "ок")),
        )
        // Midpoint cut (#357) keeps committed up to the midpoint and takes the
        // rest from the new window when the overlap matches after normalization.
        assertEquals(
            listOf("привет,", "мир", "!"),
            ChunkedTranscription.stitchWords(listOf("привет,", "мир."), listOf("привет", "мир", "!")),
        )
    }

    // ---- semi-global boundary alignment (issue #357 parity with C++ server) ----

    @Test
    fun commonPhraseFarFromTheBoundaryDoesNotDropMiddleWords() {
        // Shared fixture common_phrase_far_from_the_boundary: "of the" appears
        // far from the boundary in both windows. The old longestCommonRun
        // spliced across the interior and vaporized ~20 words.
        val joined = ChunkedTranscription.joinTexts(
            listOf(
                "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel nor is mister quilter's manner less interesting than his matter.",
                "He tells us that at this festive season of the year, with Christmas and roast",
            ),
        )

        assertEquals(
            "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel nor is mister quilter's manner less interesting than his matter. He tells us that at this festive season of the year, with Christmas and roast",
            joined,
        )
    }

    @Test
    fun repeatedPhraseSpanningTheBoundaryDoesNotDropInterveningClause() {
        // Shared fixture repeated_phrase_spanning_the_boundary: "he doesn't work"
        // appears before "too hard, said Shaggy." and again at the start of the
        // next window. Must not drop "too hard, said Shaggy."!
        val joined = ChunkedTranscription.joinTexts(
            listOf(
                "replied the new king. I hope he doesn't work too hard, said Shaggy.",
                "He doesn't work at all. In fact, there's nothing he can do",
            ),
        )

        assertEquals(
            "replied the new king. I hope he doesn't work too hard, said Shaggy. He doesn't work at all. In fact, there's nothing he can do",
            joined,
        )
    }

    @Test
    fun disagreeingCutOffEdgesStillStitchCleanly() {
        // Shared fixture disagreeing_cut_off_edges: partial words at the very
        // edges ("bee" / "ear") do not block stitching, and midpoint cut keeps
        // the clean spelling from each side ("year", "beef").
        val joined = ChunkedTranscription.joinTexts(
            listOf(
                "season of the year with christmas and roast bee",
                "ear with christmas and roast beef looming before us",
            ),
        )

        assertEquals(
            "season of the year with christmas and roast beef looming before us",
            joined,
        )
    }

    @Test
    fun unknownWordAtOverlapWithRepeatedInteriorPhraseDoesNotDeleteMiddle() {
        // Reproduces user report: an unknown/rare word breaks the boundary
        // overlap while a common 3-word phrase ("in the middle") repeats
        // inside both windows. Must concatenate rather than splice out the middle.
        val joined = ChunkedTranscription.joinTexts(
            listOf(
                "we were in the middle of testing a new feature called KleidiAI",
                "Kleidi aye and then in the middle of the benchmark it worked",
            ),
        )

        assertEquals(
            "we were in the middle of testing a new feature called KleidiAI Kleidi aye and then in the middle of the benchmark it worked",
            joined,
        )
    }
}
