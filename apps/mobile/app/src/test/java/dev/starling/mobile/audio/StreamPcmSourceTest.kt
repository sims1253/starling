package dev.starling.mobile.audio

import java.io.IOException
import java.io.InputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamPcmSourceTest {
    private class ChunkedStream(private val chunks: ArrayDeque<ByteArray>) : InputStream() {
        var closed = false

        override fun read(): Int = throw UnsupportedOperationException()

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (closed) throw IOException("closed")
            val next = chunks.removeFirstOrNull() ?: return -1
            val n = minOf(len, next.size)
            System.arraycopy(next, 0, b, off, n)
            if (n < next.size) {
                chunks.addFirst(next.copyOfRange(n, next.size))
            }
            return n
        }

        override fun close() {
            closed = true
        }
    }

    @Test
    fun preservesSampleAlignmentAcrossOddBytePipeReadsAndSignalsCleanEof() {
        val stream = ChunkedStream(
            ArrayDeque(
                listOf(
                    byteArrayOf(1, 2, 3),
                    byteArrayOf(4, 5, 6),
                ),
            ),
        )
        val source = StreamPcmSource(stream)
        val buf = ByteArray(16)

        assertEquals(2, source.read(buf, buf.size))
        assertArrayEquals(byteArrayOf(1, 2), buf.copyOf(2))

        assertEquals(4, source.read(buf, buf.size))
        assertArrayEquals(byteArrayOf(3, 4, 5, 6), buf.copyOf(4))

        assertEquals(PcmSource.EOF, source.read(buf, buf.size))
        source.release()
        assertTrue(stream.closed)
    }

    @Test
    fun stopClosesHandleAndReturnsEof() {
        val stream = ChunkedStream(ArrayDeque(listOf(byteArrayOf(1, 2, 3, 4))))
        val source = StreamPcmSource(stream)
        source.stop()
        assertTrue(stream.closed)
        assertEquals(PcmSource.EOF, source.read(ByteArray(8), 8))
    }

    @Test
    fun stalledWriterUnblocksOnPollTimeoutWhenStopped() {
        var polls = 0
        lateinit var source: StreamPcmSource
        val neverReturnsStream = object : InputStream() {
            override fun read(): Int = throw AssertionError("read should not block before poll signals readiness")
        }
        source = StreamPcmSource(
            stream = neverReturnsStream,
            closeHandle = {},
            waitForReadable = {
                polls += 1
                if (polls == 2) source.stop()
                0
            },
        )
        assertEquals(PcmSource.EOF, source.read(ByteArray(8), 8))
        assertEquals(2, polls)
    }

    @Test
    fun pollHangupReturnsCleanEofWithoutCallingRead() {
        val neverReads = object : InputStream() {
            override fun read(): Int = throw AssertionError("read should not be called after POLLHUP-only EOF")
        }
        val source = StreamPcmSource(
            stream = neverReads,
            closeHandle = {},
            waitForReadable = { StreamPcmSource.POLL_EOF },
        )
        assertEquals(PcmSource.EOF, source.read(ByteArray(8), 8))
    }
}
