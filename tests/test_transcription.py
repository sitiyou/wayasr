import numpy as np

from wayasr.transcription import audio_segments, transcribe_file


def test_continuous_speech_is_transcribed_once_without_overlap():
    pcm = np.full(16000 * 61, 1000, dtype="<i2").tobytes()
    calls = []

    def vad(frame):
        calls.append(frame)
        return 1.0

    segments = list(audio_segments(pcm, vad=vad))
    assert b"".join(segments) == pcm
    assert all(len(segment) <= 25 * 32000 for segment in segments)
    assert len(calls) == (len(pcm) // 2 + 511) // 512
    assert all(frame.shape == (512,) for frame in calls)


def test_silence_is_skipped_and_short_tail_is_kept():
    frames = [False] * 40 + [True] * 50 + [False] * 100 + [True] * 2
    probabilities = iter(frames)
    pcm = b"".join(bytes([i, 0]) * 512 for i in range(len(frames)))
    segments = list(audio_segments(pcm, vad=lambda _: next(probabilities)))
    assert segments == [pcm[32 * 1024:105 * 1024], pcm[182 * 1024:]]


def test_silent_input_makes_no_segments():
    assert list(audio_segments(b"\0" * 2000, vad=lambda _: 0)) == []
    assert list(audio_segments(b"", vad=lambda _: 1)) == []


def test_results_are_yielded_before_next_request(monkeypatch):
    from wayasr import transcription

    monkeypatch.setattr(transcription, "audio_segments", lambda *_: iter([b"first", b"second"]))
    calls = []

    class Client:
        def transcribe(self, pcm):
            calls.append(pcm)
            return pcm.decode()

    results = transcribe_file(Client(), b"audio")
    assert next(results) == "first"
    assert calls == [b"first"]
    assert next(results) == "second"
    assert calls == [b"first", b"second"]
