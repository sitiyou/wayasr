def audio_segments(pcm, max_seconds=25, vad=None):
    import numpy as np

    if len(pcm) % 2:
        raise ValueError("Expected mono 16-bit PCM at 16000 Hz")
    if not 1 <= max_seconds <= 25:
        raise ValueError("max segment must be 1–25 seconds")
    if not pcm:
        return
    if vad is None:
        from .vad import SileroVAD

        vad = SileroVAD()
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    frame_count = (len(samples) + 511) // 512
    voiced = []
    energy = []
    for index in range(frame_count):
        frame = samples[index * 512:(index + 1) * 512]
        energy.append(float(np.mean(frame * frame)))
        voiced.append(vad(np.pad(frame, (0, 512 - len(frame)))) >= 0.5)

    max_frames = max(1, int(max_seconds / 0.032))
    cursor = 0
    while cursor < frame_count:
        speech = next((i for i in range(cursor, frame_count) if voiced[i]), None)
        if speech is None:
            return
        start = max(cursor, speech - 8)
        limit = min(start + max_frames, frame_count)
        silence = 0
        end = limit
        for index in range(speech, limit):
            silence = 0 if voiced[index] else silence + 1
            if silence >= 15:
                end = index + 1
                break
        else:
            if limit < frame_count:
                search = max(speech + 1, limit - min(94, max_frames // 2))
                candidates = []
                run = 0
                for index in range(search, limit):
                    run = 0 if voiced[index] else run + 1
                    if run >= 4:
                        candidates.append((run, index + 1))
                if candidates:
                    end = max(candidates)[1]
                else:
                    end = min(range(search, limit), key=energy.__getitem__) + 1
        yield pcm[start * 1024:min(end * 1024, len(pcm))]
        cursor = end


def transcribe_file(client, pcm, max_seconds=25):
    for segment in audio_segments(pcm, max_seconds):
        text = client.transcribe(segment)
        if text:
            yield text
