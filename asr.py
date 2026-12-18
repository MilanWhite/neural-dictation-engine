"""Speech recognition with Qwen3-ASR on the GPU, transcribed in pieces while the user talks.

Generation speed in transformers is about 0.1 s per second of audio on an RTX 3060 Ti, so
transcribing a long dictation only after Caps Lock is released would take several seconds.
Instead the Segmenter cuts the recording at natural pauses and each finished piece is
transcribed in the background. On release only the last piece is left to do.
"""

import logging
import os
import queue
import re
import threading
import time
from collections import deque
from concurrent.futures import Future

import numpy as np

log = logging.getLogger("dictation")

RATE = 16000
FRAME = 480                 # 30 ms analysis frames
MIN_SEGMENT = 5.0           # seconds of audio before a pause may end a piece
MAX_SEGMENT = 20.0          # force a cut (at the quietest moment) if nobody pauses
PAUSE = 0.45                # seconds of quiet that count as a pause
MIN_SPEECH = 0.25           # pieces with less speech than this are skipped (breaths, clicks)
KEEP_EDGE = 0.2             # seconds of quiet kept around speech when trimming
MIN_LEVEL = 0.003           # frame RMS below this is always quiet


class Segmenter:
    """Energy-based pause detector that splits a 16 kHz stream into speech pieces."""

    HISTORY = 600               # frames (18 s) used to estimate noise and speech levels

    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.rms = []           # per-frame RMS for self.buf
        self.history = []       # recent frame RMS across pieces

    def _threshold(self):
        """Loudness that counts as speech: well above the quiet frames, well below the loud ones."""
        if not self.history:
            return MIN_LEVEL
        low, high = np.percentile(self.history, [10, 90])
        return float(max(MIN_LEVEL, min(low * 3.0, high * 0.5)))

    def add(self, audio):
        """Append audio; return a list of finished pieces (numpy arrays)."""
        start = len(self.rms) * FRAME
        self.buf = np.concatenate([self.buf, audio.astype(np.float32, copy=False)])
        while start + FRAME <= len(self.buf):
            value = float(np.sqrt(np.mean(self.buf[start:start + FRAME] ** 2)))
            self.rms.append(value)
            self.history.append(value)
            start += FRAME
        del self.history[:-self.HISTORY]
        return self._cut()

    def _cut(self):
        pieces = []
        frames_per_s = RATE / FRAME
        while len(self.rms) >= MIN_SEGMENT * frames_per_s:
            loud = np.asarray(self.rms) > self._threshold()
            need = int(PAUSE * frames_per_s)
            cut = None
            # The latest pause that ended at least MIN_SEGMENT into the buffer.
            quiet = 0
            for i in range(len(loud) - 1, int(MIN_SEGMENT * frames_per_s) - 1, -1):
                quiet = quiet + 1 if not loud[i] else 0
                if quiet >= need:
                    cut = i + quiet // 2
                    break
            if cut is None and len(self.rms) >= MAX_SEGMENT * frames_per_s:
                window = np.asarray(self.rms[-int(3 * frames_per_s):])
                cut = len(self.rms) - len(window) + int(np.argmin(window))
            if cut is None:
                break
            pieces.append(self.buf[:cut * FRAME])
            self.buf = self.buf[cut * FRAME:]
            self.rms = self.rms[cut:]
        return pieces

    def flush(self):
        piece, self.buf, self.rms = self.buf, np.zeros(0, np.float32), []
        return piece

    def speech_bounds(self, piece):
        """(start, end) sample indices of the speech in a piece, or None if it is all quiet."""
        if len(piece) < FRAME:
            return None
        n = len(piece) // FRAME
        rms = np.sqrt(np.mean(piece[:n * FRAME].reshape(n, FRAME) ** 2, axis=1))
        loud = np.nonzero(rms > self._threshold())[0]
        if len(loud) * FRAME < MIN_SPEECH * RATE:
            return None
        edge = int(KEEP_EDGE * RATE)
        return max(0, loud[0] * FRAME - edge), min(len(piece), (loud[-1] + 1) * FRAME + edge)


PROMPT_PREFIX = "Vocabulary: "
MIN_BARE_ECHO = 4           # listed terms in prompt order, without the prefix, that count as an echo


def vocabulary_prompt(vocabulary):
    return (PROMPT_PREFIX + ", ".join(vocabulary) + ".") if vocabulary else None


def strip_prompt_echo(text, vocabulary):
    """Remove the vocabulary prompt where the model read it back as if it had been said.

    On a piece that is nearly silent (a breath, a click, the quiet tail after release)
    the model sometimes transcribes its context: "Vocabulary: Codex, Claude Code, ...".
    Removed: "Vocabulary:" with any terms after it, and a bare comma list of at least
    MIN_BARE_ECHO terms that are consecutive in the vocabulary, the way the prompt lists
    them. Terms the speaker lists in their own order, or with "and", are kept.
    """
    terms = [t for t in vocabulary if t.strip()]
    if not text or not terms:
        return text
    order = {t.lower(): i for i, t in enumerate(terms)}
    term = "(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + ")"
    run = rf"(?<!\w){term}(?:\s*,\s*{term})*(?!\w)"
    prefixed = re.compile(rf"\b{PROMPT_PREFIX.strip()}\s*(?:{run})?\s*\.?", re.I)
    bare = re.compile(rf"{run}\s*\.?", re.I)

    def bare_echo(match):
        items = [s.strip().lower() for s in match.group(0).rstrip(" .").split(",")]
        idx = [order.get(s, -1) for s in items]
        consecutive = all(b == a + 1 for a, b in zip(idx, idx[1:]))
        return "" if len(items) >= MIN_BARE_ECHO and idx[0] >= 0 and consecutive else match.group(0)

    out = bare.sub(bare_echo, prefixed.sub("", text))
    if out == text:
        return text
    log.info("Removed echoed vocabulary prompt from transcript")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+\n|\n[ \t]+", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


class QwenASR:
    """Qwen3-ASR loaded once onto the GPU."""

    def __init__(self, model_dir, language="en"):
        self.model_dir, self.language = str(model_dir), language
        self.model = self.processor = None

    def load(self):
        os.environ["HF_HUB_OFFLINE"] = "1"                     # never fetch anything at runtime
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        import torch
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        self.torch = torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        self.device, self.dtype = device, dtype
        self.processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            self.model_dir, dtype=dtype, device_map=device, use_kernels=False, local_files_only=True).eval()
        self.transcribe(np.zeros(RATE, np.float32))  # warm up CUDA kernels
        log.info("ASR ready on %s (%s)", device, os.path.basename(self.model_dir))

    def transcribe(self, audio, vocabulary=()):
        prompt = vocabulary_prompt(vocabulary)
        inputs = self.processor.apply_transcription_request(audio, language=self.language, prompt=prompt)
        inputs = inputs.to(self.device, self.dtype)
        max_tokens = int(len(audio) / RATE * 8) + 32
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        text = self.processor.decode(out[0, inputs["input_ids"].shape[1]:], return_format="transcription_only")
        return strip_prompt_echo(text.strip(), vocabulary)


class ASRWorker:
    """One GPU thread. Pieces are transcribed in order; 'end' delivers the joined session text.

    Background work (dropped files) waits in a separate queue and only runs when no
    dictation work is waiting, so a long file never delays text you are dictating by
    more than one piece.
    """

    def __init__(self, engine, vocabulary, on_text, ready):
        self.engine, self.vocabulary, self.on_text, self.ready = engine, vocabulary, on_text, ready
        self.jobs = queue.Queue()
        self.background = deque()
        self.failed = False
        self.cancelled = set()
        self.parts = {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, session, audio):
        self.jobs.put(("piece", session, audio))

    def transcribe_background(self, audio):
        """Queue audio at low priority. Returns a Future with the text."""
        if self.failed:
            raise RuntimeError("The speech model failed to load. See dictation.log.")
        future = Future()
        self.background.append((future, audio))
        self.jobs.put(("wake", None, None))
        return future

    def _run_background(self):
        future, audio = self.background.popleft()
        if not future.set_running_or_notify_cancel():
            return
        try:
            t0 = time.monotonic()
            text = self.engine.transcribe(audio, self.vocabulary())
            log.info("File piece %.1fs audio in %.2fs", len(audio) / RATE, time.monotonic() - t0)
            future.set_result(text)
        except Exception as exc:
            future.set_exception(exc)

    def _fail_background(self, message):
        while self.background:
            future, _ = self.background.popleft()
            if future.set_running_or_notify_cancel():
                future.set_exception(RuntimeError(message))

    def end(self, session, extra):
        self.jobs.put(("end", session, (time.monotonic(), extra)))

    def cancel(self, session):
        self.cancelled.add(session)
        self.jobs.put(("drop", session, None))

    def close(self):
        self.jobs.put(("shutdown", None, None))
        self.thread.join(timeout=5)

    def _run(self):
        try:
            self.engine.load()
        except Exception:
            log.exception("ASR model failed to load")
            self.failed = True
            self._fail_background("The speech model failed to load. See dictation.log.")
            return
        self.ready.set()
        while True:
            try:
                kind, session, payload = self.jobs.get(block=not self.background)
            except queue.Empty:  # no dictation work waiting: do one piece of a file
                self._run_background()
                continue
            if kind == "shutdown":
                self._fail_background("Dictation is shutting down.")
                return
            try:
                if kind == "wake":
                    continue
                if kind == "drop":
                    self.parts.pop(session, None)
                    self.cancelled.discard(session)
                elif session in self.cancelled:
                    continue
                elif kind == "piece":
                    t0 = time.monotonic()
                    text = self.engine.transcribe(payload, self.vocabulary())
                    log.info("ASR piece %.1fs audio in %.2fs", len(payload) / RATE, time.monotonic() - t0)
                    if text:
                        self.parts.setdefault(session, []).append(text)
                elif kind == "end":
                    released, extra = payload
                    text = " ".join(self.parts.pop(session, []))
                    log.info("ASR finished %.2fs after release -> %d chars", time.monotonic() - released, len(text))
                    self.on_text(text, extra)  # also when empty, so the "thinking" state clears
            except Exception:
                log.exception("ASR error")
