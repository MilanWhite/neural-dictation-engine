"""Transcribe audio or video files dropped on the dictation bar.

A file is decoded with PyAV (which bundles FFmpeg, so mp3, m4a, wav, ogg, flac, opus and
the audio track of mp4/mkv/webm videos all work), mixed down to 16 kHz mono and lightly
normalized. It is then cut at pauses with the same Segmenter as live dictation, and the
pieces go to the speech model the app already has on the GPU. They run at low priority,
between dictations, so Caps Lock stays responsive while a long file is transcribed.

The transcript gets only light cleanup: filler words (um, uh) are dropped and paragraphs
start at long pauses. Nothing is reworded, and nothing leaves the computer.
"""

import concurrent.futures
import logging
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np

import asr

log = logging.getLogger("dictation")

RATE = asr.RATE
CHUNK = RATE // 2           # feed the segmenter half a second at a time, like a fast microphone
TARGET_PEAK = 0.7           # normalize so the loud parts of speech reach this level
MAX_GAIN = 20.0             # never boost a quiet recording by more than 26 dB
PARAGRAPH_GAP = 1.5         # seconds of silence after a full sentence that start a new paragraph
PARAGRAPH_WORDS = 150       # a long paragraph also breaks at the next full sentence

FILLER = r"(?<![\w'-])(?:um+|uh+|uhm|erm)(?![\w'-])"
SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")


# --------------------------------------------------------------------------- audio

def load_audio(path):
    """Decode the first audio track of any media file to float32 mono at 16 kHz."""
    import av  # imported here so the app still starts if PyAV is missing

    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("The file has no audio track.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        try:
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
        except av.error.FFmpegError:
            if not chunks:
                raise
            log.warning("File decoding stopped early; transcribing the part that decoded")
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def normalize(audio):
    """Remove DC offset and bring quiet or loud recordings to a consistent level."""
    if not len(audio):
        return audio
    audio = audio - np.float32(np.mean(audio))
    sample = np.abs(audio[::7]) if len(audio) > 7 * RATE else np.abs(audio)
    peak = float(np.percentile(sample, 99.9))  # ignore the odd click
    if peak < 1e-6:
        return audio.astype(np.float32, copy=False)
    gain = min(MAX_GAIN, TARGET_PEAK / peak)
    return np.clip(audio * np.float32(gain), -1.0, 1.0).astype(np.float32, copy=False)


def speech_pieces(audio):
    """Yield (gap_before_seconds, speech_audio, end_sample) for each piece that holds speech."""
    segmenter = asr.Segmenter()
    offset, previous_end = 0, None

    def take(piece):
        nonlocal offset, previous_end
        bounds = segmenter.speech_bounds(piece)
        result = None
        if bounds:
            start, end = offset + bounds[0], offset + bounds[1]
            gap = 0.0 if previous_end is None else (start - previous_end) / RATE
            result = (gap, piece[bounds[0]:bounds[1]], end)
            previous_end = end
        offset += len(piece)
        return result

    for i in range(0, len(audio), CHUNK):
        for piece in segmenter.add(audio[i:i + CHUNK]):
            found = take(piece)
            if found:
                yield found
    found = take(segmenter.flush())
    if found:
        yield found


# --------------------------------------------------------------------------- text

def strip_fillers(text):
    """Drop um/uh/erm and tidy the punctuation and capitals around them."""
    flags = re.IGNORECASE
    text = re.sub(rf",\s*{FILLER}\s*,\s*", " ", text, flags=flags)              # "I was, uh, thinking"
    text = re.sub(rf"(^|[.?!]\s+){FILLER}[,.?!]?\s+(\w)",                       # "Um, so we" -> "So we"
                  lambda m: m.group(1) + m.group(2).upper(), text, flags=flags)
    text = re.sub(rf"([.?!,])\s*{FILLER}[.?!,]*(?=\s|$)", r"\1", text, flags=flags)  # "That's it. Um."
    text = re.sub(rf"\s*{FILLER},?", "", text, flags=flags)                     # "the uh store", "then um."
    text = re.sub(r"^[\s.,]+", "", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def assemble(parts):
    """Join (gap_seconds, text) pieces into paragraphs of cleaned text."""
    paragraphs, words = [[]], 0
    for gap, text in parts:
        text = text.strip()
        if not text:
            continue
        current = paragraphs[-1]
        if current and SENTENCE_END.search(current[-1]) and (gap >= PARAGRAPH_GAP or words >= PARAGRAPH_WORDS):
            paragraphs.append([])
            words = 0
        paragraphs[-1].append(text)
        words += len(text.split())
    out = []
    for paragraph in paragraphs:
        text = strip_fillers(" ".join(paragraph))
        if text:
            out.append(text[:1].upper() + text[1:])
    return "\n\n".join(out)


def save_transcript(source, text, fallback_dir):
    """Write '<name> - transcript.txt' next to the source file, or in fallback_dir if that fails."""
    source = Path(source)
    for folder in (source.parent, Path(fallback_dir)):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{source.stem} - transcript.txt"
            n = 2
            while target.exists():
                target = folder / f"{source.stem} - transcript ({n}).txt"
                n += 1
            target.write_text(text + "\n", encoding="utf-8")
            return target
        except OSError:
            log.warning("Could not save the transcript in %s", "the file's folder" if folder == source.parent
                        else "the fallback folder")
    return None


# --------------------------------------------------------------------------- background job

class FileTranscriber:
    """One thread that works through dropped files in order.

    status["file"] is None when idle, otherwise the progress of the current file (0 to 1),
    for the bar to draw. on_result(source, text) and on_error(source, message) are called
    from this thread.
    """

    def __init__(self, worker, status, on_result, on_error):
        self.worker, self.status = worker, status
        self.on_result, self.on_error = on_result, on_error
        self.pending = queue.Queue()
        self.generation = 0  # bumped by cancel(); jobs from an older generation stop
        self.status["file"] = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @property
    def busy(self):
        return self.status.get("file") is not None

    def add(self, paths):
        paths = [Path(p) for p in paths]
        if paths:
            self.status["file"] = self.status.get("file") or 0.0
        for path in paths:
            self.pending.put((self.generation, path))

    def cancel(self):
        self.generation += 1
        log.info("File transcription cancelled")

    def close(self):
        self.generation += 1
        self.pending.put(None)

    def _run(self):
        while True:
            job = self.pending.get()
            if job is None:
                return
            generation, path = job
            if generation == self.generation:
                self.status["file"] = 0.0
                try:
                    self._transcribe(path, generation)
                except Exception as exc:
                    log.exception("File transcription failed")
                    self.on_error(path, f"Could not transcribe {path.name}.\n\n{_describe(exc)}")
            if self.pending.empty():
                self.status["file"] = None

    def _transcribe(self, path, generation):
        if not path.is_file():
            self.on_error(path, f"{path.name} is not a file. Drop an audio or video file.")
            return
        t0 = time.monotonic()
        audio = normalize(load_audio(path))
        total = max(1, len(audio))
        log.info("File decoded: %.1fs of audio in %.2fs", len(audio) / RATE, time.monotonic() - t0)

        jobs = []
        for gap, speech, end in speech_pieces(audio):
            if generation != self.generation:
                return
            jobs.append((self.worker.transcribe_background(speech), gap, end))
        try:
            parts = []
            for future, gap, end in jobs:
                while True:
                    if generation != self.generation:
                        return
                    try:
                        parts.append((gap, future.result(timeout=0.25)))
                        break
                    except concurrent.futures.TimeoutError:
                        continue
                self.status["file"] = end / total
        finally:
            for future, _, _ in jobs:
                future.cancel()  # no-op for finished pieces; frees the GPU queue after a cancel

        text = assemble(parts)
        log.info("File transcribed: %.1fs of audio, %d speech piece(s) in %.1fs -> %d chars",
                 len(audio) / RATE, len(jobs), time.monotonic() - t0, len(text))
        if not text:
            self.on_error(path, f"No speech was found in {path.name}.")
            return
        self.on_result(path, text)


def _describe(exc):
    name = type(exc).__name__
    if name in ("InvalidDataError", "FileNotFoundError") or "av.error" in type(exc).__module__:
        return "It does not look like an audio or video file this app can read."
    return str(exc) or name
