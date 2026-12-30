import logging
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import queue
import subprocess
import sys
import threading
import time
import unicodedata
from typing import NamedTuple

from .agreement import SENTENCE_BOUNDARY, WORD, agreed_words, cut_prefix, keep_confirmed
from .client import create_client
from .diagnostics import live_logging


logger = logging.getLogger(__name__)


class AlignedCut(NamedTuple):
    chunks: int
    text: str


class RecognitionRequest(NamedTuple):
    audio: bytes
    segment: int
    overlap: int
    end: bool
    can_commit: bool
    near_limit: bool
    final_text: str | None
    submitted: float


class AudioSegmenter:
    def __init__(self, max_chunks, lookback_chunks=94, overlap_chunks=16, soft_chunks=156):
        self.max_chunks = max_chunks
        self.soft_chunks = soft_chunks
        self.lookback_chunks = min(lookback_chunks, max_chunks // 2)
        self.overlap_chunks = min(overlap_chunks, max_chunks // 4)
        self.preroll = deque(maxlen=8)
        self.frames = []
        self.voiced = []
        self.silence = 0
        self.overlap = 0

    def push(self, raw, voiced, defer_fallback=False):
        if not self.frames:
            if not voiced:
                self.preroll.append(raw)
                return None
            self.frames = list(self.preroll)
            self.voiced = [False] * len(self.frames)
            self.preroll.clear()
        self.frames.append(raw)
        self.voiced.append(voiced)
        self.silence = 0 if voiced else self.silence + 1
        if not defer_fallback:
            return self.fallback()
        return None

    def fallback(self):
        # A pause ends the utterance even when the final text has no punctuation.
        if self.silence >= (10 if self.can_commit else 15):
            return self.finish()
        if len(self.frames) < self.max_chunks:
            return None
        candidates = []
        start = max(1, len(self.frames) - self.lookback_chunks)
        run = 0
        for index in range(start, len(self.frames)):
            run = 0 if self.voiced[index] else run + 1
            if run >= 4:
                candidates.append((run, index + 1))
        cut = max(candidates)[1] if candidates else len(self.frames)
        overlap = 0 if candidates else self.overlap_chunks
        return self._cut(cut, overlap)

    @property
    def can_commit(self):
        return len(self.frames) >= self.soft_chunks

    def commit(self, cut, aligned=False):
        minimum = max(self.overlap + 5, self.overlap_chunks + 1) if aligned else self.soft_chunks
        if (not minimum <= cut <= len(self.frames)
                or sum(self.voiced[self.overlap:cut]) < 5):
            return None
        # An aligned word already owns its audio. Replay context only for
        # estimated boundaries, where a word might straddle the cut.
        return self._cut(cut, 0 if aligned else self.overlap_chunks)

    def _cut(self, cut, overlap=0):
        result = self._result(cut, False)
        self.frames = self.frames[cut - overlap:]
        self.voiced = self.voiced[cut - overlap:]
        self.overlap = overlap
        self.silence = 0
        for voiced in reversed(self.voiced):
            if voiced:
                break
            self.silence += 1
        return result

    def _result(self, cut, end):
        if sum(self.voiced[self.overlap:cut]) < 5:
            return None
        return b"".join(self.frames[:cut]), self.overlap, end

    def finish(self):
        result = self._result(len(self.frames), True)
        self.frames = []
        self.voiced = []
        self.silence = self.overlap = 0
        return result


class SubtitleOutput:
    def __init__(self, view=None, overlay=None):
        self.view = view
        self.dynamic_terminal = view is None and overlay is None
        self.inline = self.dynamic_terminal and not logger.isEnabledFor(logging.INFO)
        self.overlay = overlay
        self.previous = ""
        self.confirmed = ""
        self.pending = ""
        self.last_final = ""

    def update(self, text, final=False, overlap=0, end=True, preserve_tail=False, flush_pending=False):
        if overlap:
            current = [(index, char) for index, char in enumerate(text)
                       if not char.isspace() and not unicodedata.category(char).startswith("P")]
            previous = [(index, char) for index, char in enumerate(self.last_final)
                        if not char.isspace() and not unicodedata.category(char).startswith("P")]
            current_text = "".join(char for _, char in current)
            previous_text = "".join(char for _, char in previous)
            limit = min(len(current), len(previous), max(1, int(overlap * 0.032 * 24)))
            for size in range(limit, 2, -1):
                prefix = current_text[:size]
                start = previous[-size][0]
                prefix_end = current[size - 1][0] + 1
                if (previous_text[-size:].casefold() == prefix.casefold()
                        and len(set(prefix)) >= 3
                        and not (prefix[-1].isascii() and prefix[-1].isalnum()
                                 and prefix_end < len(text)
                                 and text[prefix_end].isascii() and text[prefix_end].isalnum())
                        and not (prefix[0].isascii() and prefix[0].isalnum()
                                 and start > 0 and self.last_final[start - 1].isascii()
                                 and self.last_final[start - 1].isalnum())):
                    text = text[current[size][0]:] if size < len(current) else ""
                    break
        if not final:
            text = keep_confirmed(self.confirmed, text)
            candidate = agreed_words(self.previous, text)
            if len(candidate) > len(self.confirmed):
                self.confirmed = candidate
            stable = len(self.confirmed)
            self.previous = text
            logger.info("preview stable=%d pending=%d", len(self.pending) + stable, len(text) - stable)
            logger.debug("preview text=%r", self.pending + text)
            if self.view:
                self.view.partial(self.pending + text[:stable], text[stable:])
            if self.overlay:
                self.overlay.partial(self.pending + text[:stable], text[stable:])
            if self.inline:
                sys.stdout.write("\r\033[K" + self.pending + text[:stable]
                                 + "\033[2m" + text[stable:] + "\033[0m")
            elif self.dynamic_terminal:
                sys.stdout.write(self.pending + text + "\n")
        else:
            remainder = ""
            if preserve_tail and not end and self.previous.startswith(text):
                remainder = self.previous[len(text):]
            tail = remainder.lstrip()
            if end:
                text = keep_confirmed(self.confirmed, text, final=True)
            self.confirmed = self.confirmed[len(text):].lstrip() if tail else ""
            self.previous = tail
            self.last_final = text
            separator = " " if self.pending and text and self.pending[-1].isascii() and text[0].isascii() else ""
            combined = self.pending + separator + text
            lines = []
            start = 0
            for match in SENTENCE_BOUNDARY.finditer(combined):
                lines.append(combined[start:match.end()].strip())
                start = match.end()
            self.pending = combined[start:].lstrip()
            if (end or preserve_tail or flush_pending) and self.pending:
                lines.append(self.pending)
                self.pending = ""
            self._commit(lines, self.pending + tail, combined + remainder)
        if not self.view:
            sys.stdout.flush()

    def _commit(self, lines, preview, display):
        logger.info("commit lines=%d preview=%d", len(lines), len(preview))
        logger.debug("commit lines=%r preview=%r", lines, preview)
        if self.view:
            for line in lines:
                self.view.sentence(line)
            self.view.partial(preview)
        else:
            if self.inline:
                sys.stdout.write("\r\033[K")
            for line in lines:
                sys.stdout.write(line + "\n")
            if self.dynamic_terminal and preview:
                sys.stdout.write(preview + ("" if self.inline else "\n"))

        # Send a single snapshot with the original sentence spacing. A cut
        # changes which words can be revised, not where they are displayed.
        if self.overlay:
            if not lines:
                self.overlay.partial(preview)
            elif preview:
                self.overlay.partial(preview, committed=display.removesuffix(preview))
            else:
                self.overlay.sentence(display)

    def flush(self):
        if self.pending or not self.dynamic_terminal:
            self._commit([self.pending] if self.pending else [], "", self.pending)
        self.pending = ""
        if not self.view:
            sys.stdout.flush()


class TranscriptionWorker:
    def __init__(self, client, max_pending=16, view=None, overlay=None, aligner=None):
        self.client = client
        self.aligner = aligner
        self.alignment_attempt = None
        self.alignment_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forced-alignment") if aligner is not None else None
        self.alignment_future = None
        self.finals = queue.Queue(maxsize=max_pending)
        self.partial = None
        self.cuts = queue.SimpleQueue()
        self.previous_partial = None
        self.stable_snapshot = None
        self.condition = threading.Condition()
        self.closed = False
        self.segment = 0
        self.finalized_segment = -1
        self.view = view
        self.output = SubtitleOutput(view, overlay)
        self.thread = threading.Thread(target=self.run, name="asr-inference")
        self.thread.start()

    def submit(self, audio, segment, final=False, overlap=0, end=True, can_commit=False,
               final_text=None, near_limit=False):
        request = RecognitionRequest(audio, segment, overlap, end, can_commit, near_limit,
                                     final_text, time.monotonic())
        with self.condition:
            self.segment = segment
            if self.partial is not None:
                logger.info("drop preview segment=%d frames=%d reason=superseded",
                            self.partial.segment, len(self.partial.audio) // 1024)
            if final:
                self.partial = None
                self.finals.put_nowait(request)
                self.finalized_segment = segment
            else:
                self.partial = request
            logger.info("submit segment=%d frames=%d final=%s overlap=%d queued_finals=%d",
                        segment, len(audio) // 1024, final, overlap, self.finals.qsize())
            self.condition.notify()

    def take_cut(self, segment):
        while True:
            try:
                candidate, cut = self.cuts.get_nowait()
            except queue.Empty:
                return None
            if candidate == segment:
                # Alignment may complete between two previews. Discard a
                # boundary superseded before capture gets to consume it.
                if isinstance(cut, AlignedCut):
                    with self.condition:
                        latest = self.previous_partial
                        if latest and latest[0] == segment and not latest[1].startswith(cut.text):
                            logger.info("drop cut segment=%d reason=revised", segment)
                            continue
                return cut
            logger.info("drop cut segment=%d reason=stale current=%d", candidate, segment)

    def request_cut(self, audio, text, segment, previous, near_limit=False):
        if previous is None or previous[0] != segment:
            return
        prefix = cut_prefix(previous[1], text, near_limit and self.aligner is not None)
        if not prefix:
            return
        cut = None
        if self.aligner is not None and self.alignment_attempt != (segment, prefix):
            self.alignment_attempt = (segment, prefix)
            started = time.monotonic()
            logger.info("align segment=%d frames=%d prefix=%d", segment, len(audio) // 1024, len(prefix))
            try:
                if not self.client.language:
                    self.aligner.language = self.client.detected_language
                chunks = self.aligner.cut(audio, text, prefix)
                if WORD.search(text, len(prefix)) and chunks >= len(audio) // 1024:
                    raise ValueError("Alignment leaves no audio for the remaining transcript")
                cut = AlignedCut(chunks, prefix)
                logger.info("aligned segment=%d cut=%d elapsed_ms=%.1f", segment, chunks,
                            (time.monotonic() - started) * 1000)
            except Exception as error:
                logger.warning("alignment failed segment=%d elapsed_ms=%.1f error=%s",
                               segment, (time.monotonic() - started) * 1000, type(error).__name__)
                logger.debug("Forced alignment failed: %s", error, exc_info=True)
        if self.aligner is None and cut is None and previous[1] == text and len(prefix) == len(text):
            cut = len(audio) // 1024
        if cut is not None:
            with self.condition:
                if segment != self.segment or segment <= self.finalized_segment or self.closed:
                    logger.info("drop cut segment=%d reason=stale current=%d", segment, self.segment)
                    return
                self.cuts.put((segment, cut))

    def _publish(self, request, text, final, reused):
        previous = self.previous_partial
        segment, overlap, end = request.segment, request.overlap, request.end
        if reused and text and previous and previous[0] == segment:
            # Use the confirmed spelling on screen when the
            # aligner saw revised punctuation or casing.
            raw = previous[1]
            tail = raw[len(text):]
            display = self.output.previous
            if raw.startswith(text) and display.endswith(tail):
                text = display[:len(display) - len(tail)]
                overlap = 0  # Display text was already deduplicated.
        self.output.update(text, final, overlap, end,
                           preserve_tail=final and reused, flush_pending=final)
        self.stable_snapshot = None
        if not final and text and previous == (segment, text):
            self.stable_snapshot = (segment, request.audio)
        self.previous_partial = None if final else (segment, text)

    def run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.closed or not self.finals.empty() or self.partial is not None
                    )
                    if not self.finals.empty():
                        request = self.finals.get_nowait()
                        final = True
                    elif self.partial is not None:
                        request = self.partial
                        self.partial = None
                        final = False
                    else:
                        return
                audio, segment, final_text = request.audio, request.segment, request.final_text
                started = time.monotonic()
                logger.info("start segment=%d frames=%d final=%s wait_ms=%.1f",
                            segment, len(audio) // 1024, final, (started - request.submitted) * 1000)
                if self.view:
                    self.view.set_status("Transcribing")
                try:
                    source = "aligned" if final_text is not None else "asr"
                    if final and final_text is None and self.stable_snapshot == (segment, audio):
                        final_text = self.previous_partial[1]
                        source = "stable"
                    text = final_text if final and final_text is not None else self.client.transcribe(audio)
                    elapsed = time.monotonic() - started
                    logger.info("result segment=%d frames=%d final=%s source=%s elapsed_ms=%.1f chars=%d",
                                segment, len(audio) // 1024, final, source, elapsed * 1000, len(text))
                    logger.debug("result segment=%d text=%r", segment, text)
                    with self.condition:
                        stale = segment != self.segment or segment <= self.finalized_segment or self.closed
                        if final or not stale:
                            previous = self.previous_partial
                            self._publish(request, text, final, final_text is not None)
                        else:
                            logger.info("drop preview segment=%d reason=stale current=%d finalized=%d closed=%s",
                                        segment, self.segment, self.finalized_segment, self.closed)
                    if not final and not stale and request.can_commit:
                        if self.alignment_executor is None:
                            self.request_cut(audio, text, segment, previous)
                        elif self.alignment_future is None or self.alignment_future.done():
                            self.alignment_future = self.alignment_executor.submit(
                                self.request_cut, audio, text, segment, previous, request.near_limit
                            )
                    if final and final_text is None:
                        duration = len(audio) / 32000
                        if self.view:
                            self.view.metrics(duration, elapsed, self.finals.qsize())
                except Exception as error:
                    logger.error("recognition failed segment=%d final=%s: %s", segment, final, error,
                                 exc_info=logger.isEnabledFor(logging.DEBUG))
                    if final:
                        # A failed window cannot be a baseline for the next one.
                        self.previous_partial = self.stable_snapshot = None
                        self.output.previous = self.output.confirmed = self.output.last_final = ""
                        self.output.flush()
                    if self.view:
                        self.view.show_error(error)
                finally:
                    if self.view:
                        self.view.set_status("Finishing" if self.closed else "Listening")
        finally:
            try:
                self.output.flush()
            finally:
                try:
                    self.client.close()
                finally:
                    if self.alignment_executor is not None:
                        self.alignment_executor.shutdown(wait=True)
                    if self.aligner is not None:
                        self.aligner.close()

    def close(self):
        with self.condition:
            self.closed = True
            self.partial = None
            self.condition.notify()
        self.thread.join()


def run(args):
    with live_logging():
        logger.info("session started backend=%s overlay=%s alignment=%s partial_interval=%s max_segment=%s",
                    getattr(args, "backend", "llama.cpp"), args.overlay, bool(getattr(args, "aligner_url", None)),
                    args.partial_interval, args.max_segment)
        try:
            _run(args)
        finally:
            logger.info("session stopped")


def _run(args):
    if args.partial_interval < 0 or not 1 <= args.max_segment <= 25:
        raise ValueError("partial interval must be nonnegative; max segment must be 1–25 seconds")
    if getattr(args, "aligner_url", None) and not args.partial_interval:
        raise ValueError("Forced alignment requires a positive --partial-interval.")
    if not shutil.which("parec"):
        raise ValueError("live capture requires parec (Linux PulseAudio or PipeWire-Pulse)")

    if args.overlay:
        from .overlay import WaylandOverlay

        with WaylandOverlay(args.overlay_font_size, args.overlay_duration) as overlay:
            capture(args, overlay)
    else:
        capture(args)


def capture(args, overlay=None):
    import numpy as np
    from .vad import SileroVAD

    vad = SileroVAD()
    view = None
    if overlay is None and not args.plain and sys.stdout.isatty():
        from .tui import ASRView

        view = ASRView(args.source, args.language, args.url)
    client = create_client(getattr(args, "backend", "llama.cpp"), args.url, args.language, args.timeout,
                           getattr(args, "asr_model", None))
    client.detect_language = bool(getattr(args, "aligner_url", None) and not args.language)
    aligner = None
    if getattr(args, "aligner_url", None):
        from .alignment import ForcedAligner

        aligner = ForcedAligner(args.aligner_url, args.aligner_model, args.language, args.timeout)
    try:
        response = client.session.get(client.url + "/health", timeout=10)
        response.raise_for_status()
        proc = subprocess.Popen([
            "parec", "--format=s16le", "--rate=16000", "--channels=1",
            "--latency-msec=20", "-d", args.source,
        ], stdout=subprocess.PIPE)
    except BaseException:
        client.close()
        if aligner is not None:
            aligner.close()
        raise
    worker = TranscriptionWorker(client, view=view, overlay=overlay, aligner=aligner)
    segmenter = AudioSegmenter(int(args.max_segment * 16000 / 512))
    segment = 0
    last_partial = time.monotonic()

    def submit_final(result, reason, final_text=None):
        nonlocal segment, last_partial
        if result is not None:
            audio, overlap, end = result
            logger.info("boundary segment=%d reason=%s frames=%d remaining=%d",
                        segment, reason, len(audio) // 1024, len(segmenter.frames))
            options = {"final_text": final_text} if final_text is not None else {}
            worker.submit(audio, segment, final=True, overlap=overlap, end=end, **options)
        segment += 1
        last_partial = time.monotonic()

    def submit_ready_cut():
        if worker.cuts.empty():
            return False
        # A preview must not revise the prefix between take_cut's check
        # and submit marking this segment final.
        with worker.condition:
            cut = worker.take_cut(segment)
            if cut is None:
                return False
            aligned = isinstance(cut, AlignedCut)
            chunks = cut.chunks if aligned else cut
            result = segmenter.commit(chunks, aligned=aligned)
            if result is None:
                logger.info("drop cut segment=%d frames=%d reason=invalid", segment, chunks)
                return False
            submit_final(result, "aligned" if aligned else "punctuation", cut.text if aligned else None)
            return True

    if not view:
        print("Listening; Ctrl+C to stop.", file=sys.stderr)
    try:
        if view:
            view.live.start(refresh=True)
        while True:
            raw = proc.stdout.read(1024)
            if len(raw) != 1024:
                if raw:
                    logger.warning("Discarding incomplete audio frame bytes=%d", len(raw))
                    if view:
                        view.show_error("Discarding incomplete audio frame")
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            probability = vad(samples)
            voiced = probability >= 0.5
            segmenter.push(raw, voiced, defer_fallback=True)
            submitted = submit_ready_cut()
            if not submitted:
                result = segmenter.fallback()
                if result is not None:
                    submit_final(result, "pause" if result[2] else "limit")
                    submitted = True
            if view:
                view.audio(voiced, len(segmenter.frames) * 0.032)
            if overlay:
                # Serialize pending draws with publication by the ASR worker.
                with worker.condition:
                    overlay.tick()
            if (not submitted and args.partial_interval and sum(segmenter.voiced[segmenter.overlap:]) >= 5
                  and time.monotonic() - last_partial >= args.partial_interval):
                near_limit = aligner is not None and len(segmenter.frames) >= 0.8 * segmenter.max_chunks
                worker.submit(b"".join(segmenter.frames), segment, overlap=segmenter.overlap,
                              can_commit=segmenter.can_commit or near_limit, near_limit=near_limit)
                last_partial = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        try:
            if view:
                view.set_status("Finishing")
            submit_final(segmenter.finish(), "shutdown")
        finally:
            try:
                worker.close()
            finally:
                if view:
                    view.set_status("Stopped")
                    view.live.stop()

