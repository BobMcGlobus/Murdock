// SPDX-License-Identifier: MIT
package io.github.bobmcglobus.murdock;

import java.io.ByteArrayOutputStream;
import java.util.ArrayDeque;

/** The last seconds of the microphone, in memory only: 16 kHz mono PCM16. */
final class RecentSound {
    static final int BYTES_PER_MS = 32;
    private static final long NANOS_PER_MS = 1_000_000L;
    /** More than is ever sent: a send may have to wait for the one before it. */
    private static final long KEEP_NANOS = 15_000 * NANOS_PER_MS;
    /** A longer gap means the microphone was off, and what came before is over. */
    private static final long GAP_NANOS = 500 * NANOS_PER_MS;

    /** A stretch of sound and how much of it lies before the wake word was reported. */
    static final class Cut {
        final byte[] pcm;
        final int beforeMs;

        Cut(byte[] pcm, int beforeMs) {
            this.pcm = pcm;
            this.beforeMs = beforeMs;
        }
    }

    private static final class Chunk {
        final long start;
        final byte[] pcm;

        Chunk(long start, byte[] pcm) {
            this.start = start;
            this.pcm = pcm;
        }

        long end() {
            return start + pcm.length / 2 * NANOS_PER_MS / 16;
        }
    }

    private final ArrayDeque<Chunk> chunks = new ArrayDeque<>();

    synchronized void add(long startNanos, byte[] pcm) {
        Chunk last = chunks.peekLast();
        // Times of System.nanoTime() may only be compared by their difference.
        if (last != null && Math.abs(startNanos - last.end()) > GAP_NANOS) chunks.clear();
        chunks.addLast(new Chunk(startNanos, pcm));
        while (startNanos - chunks.peekFirst().end() > KEEP_NANOS) chunks.removeFirst();
    }

    synchronized void clear() {
        chunks.clear();
    }

    /** What was heard from {@code beforeMs} before {@code moment} until {@code afterMs} after it. */
    synchronized Cut around(long moment, int beforeMs, int afterMs) {
        ByteArrayOutputStream before = new ByteArrayOutputStream();
        ByteArrayOutputStream after = new ByteArrayOutputStream();
        for (Chunk chunk : chunks) {
            // Where in this chunk the stretch begins, the moment is and it ends.
            int from = offset(chunk, moment - beforeMs * NANOS_PER_MS);
            int middle = offset(chunk, moment);
            int to = offset(chunk, moment + afterMs * NANOS_PER_MS);
            before.write(chunk.pcm, from, middle - from);
            after.write(chunk.pcm, middle, to - middle);
        }
        int ms = before.size() / BYTES_PER_MS;
        byte[] tail = after.toByteArray();
        before.write(tail, 0, tail.length);
        return new Cut(before.toByteArray(), ms);
    }

    /** The byte of a chunk that a moment falls on, kept within the chunk and on a whole sample. */
    private static int offset(Chunk chunk, long moment) {
        long samples = (moment - chunk.start) * 16 / NANOS_PER_MS;
        return (int) Math.max(0, Math.min(chunk.pcm.length / 2, samples)) * 2;
    }
}
