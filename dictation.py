"""Neural Dictation Engine - a Wispr Flow-style dictation bar for Windows.

Caps Lock hold      -> push-to-talk (release to insert text)
Caps Lock double-tap -> hands-free (press Caps Lock again to insert text)
Click the dot        -> microphone input settings
Right-click the bar  -> menu with dictionary, file transcription and quit
Drop a file on the bar -> transcribe an audio/video file into a text file and the clipboard

Pipeline: mic -> Qwen3-ASR 1.7B on the GPU (transcribed at pauses while you talk)
          -> local Qwen3.5 cleanup through llama.cpp -> paste.
"""

import ctypes
import logging
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
from collections import deque
from ctypes import wintypes
from pathlib import Path
from tkinter import ttk

import numpy as np
import pyperclip
import sounddevice as sd
import soxr
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import asr
import audio_files
import cleanup
from download_models import ASR_DIR, LLAMA_SERVER, LLM_MODEL

ROOT = Path(__file__).resolve().parent
MIC_PREFERENCE = ROOT / "microphone.txt"
DICTIONARY = ROOT / "dictionary.txt"
TRANSCRIPTS = ROOT / "transcripts"  # used only when a transcript can't be saved next to its file
MEDIA_TYPES = ("*.mp3 *.m4a *.wav *.ogg *.oga *.opus *.flac *.aac *.wma *.amr *.3gp *.webm *.mp4 *.mkv "
               "*.mov *.avi")

SAMPLE_RATE = asr.RATE
HOLD_SECONDS = 0.30        # held longer than this = push-to-talk
DOUBLE_TAP_SECONDS = 0.40  # second tap within this window = hands-free
TAIL_SECONDS = 0.15        # keep recording briefly after release so the last word isn't clipped
MAX_VOCABULARY = 150

logging.basicConfig(
    filename=ROOT / "dictation.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logging.captureWarnings(True)
log = logging.getLogger("dictation")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

DICTIONARY_HEADER = """# Personal dictionary for dictation. One word, name or phrase per line, spelled the way
# you want it typed. Speech recognition and cleanup both use it. Lines starting with #
# are ignored. Changes apply to the next dictation; no restart needed.
"""


def load_vocabulary():
    try:
        lines = DICTIONARY.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    terms = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    return list(dict.fromkeys(terms))[:MAX_VOCABULARY]


def open_dictionary():
    if not DICTIONARY.exists():
        DICTIONARY.write_text(DICTIONARY_HEADER, encoding="utf-8")
    os.startfile(DICTIONARY)

# --------------------------------------------------------------------------- recording + STT

def microphone_devices():
    """Group recording endpoints by name in preferred audio API order."""
    apis = {api["name"]: api for api in sd.query_hostapis()}
    inputs = {}
    for name in ("Windows WASAPI", "Windows DirectSound", "MME", "Windows WDM-KS"):
        if name not in apis:
            continue
        for index in apis[name]["devices"]:
            device = sd.query_devices(index)
            if device["max_input_channels"] > 0:
                inputs.setdefault(device["name"], []).append((device, name))
    return inputs


def windows_default_microphone():
    for api in sd.query_hostapis():
        if api["name"] == "Windows WASAPI" and api["default_input_device"] >= 0:
            return sd.query_devices(api["default_input_device"]), api["name"]
    device = sd.query_devices(kind="input")
    return device, sd.query_hostapis(device["hostapi"])["name"]


class Recorder:
    """Owns the mic. Its worker thread resamples audio, finds pauses and hands pieces to the ASR worker."""

    def __init__(self, asr_worker):
        self.asr = asr_worker
        self.q = queue.Queue()
        self.mic = None
        self.devices_lock = threading.RLock()
        self.levels = deque([0.0] * 11, maxlen=11)
        self.rate = SAMPLE_RATE
        self.peak = 0.0
        self.session = 0
        self.target_app = ("", "")
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _audio(self, indata, frames, t, status):
        if status:
            log.warning("Microphone callback: %s", status)
        chunk = indata[:, 0].copy()
        self.peak = max(self.peak, float(np.max(np.abs(chunk))))
        self.levels.append(float(np.sqrt(np.mean(chunk * chunk))))
        self.q.put(("audio", chunk))

    def start(self):
        # PortAudio caches devices/defaults. Refresh only with no open stream.
        try:
            self.target_app = cleanup.foreground_app()  # the window the text will be typed into
        except Exception:
            self.target_app = ("", "")
        with self.devices_lock:
            self._close_mic()
            sd._terminate()
            sd._initialize()
            choice = self.microphone_preference()
            devices = microphone_devices()
            if not choice:
                device, api = windows_default_microphone()
                candidates = [(device, api)]
                candidates.extend((other, backend) for other, backend in devices.get(device["name"], ())
                                  if other["index"] != device["index"])
            else:
                candidates = devices.get(choice)
            if not candidates:
                raise RuntimeError(f"Microphone unavailable: {choice}. Choose an input on the dictation bar.")
            for device, api in candidates[:-1]:
                try:
                    self._open_mic(device, api)
                    return
                except sd.PortAudioError as exc:
                    log.warning("Could not open %s via %s: %s", device["name"], api, exc)
            self._open_mic(*candidates[-1])

    def _open_mic(self, device, api):
        index = device["index"]
        self.rate = SAMPLE_RATE
        try:
            sd.check_input_settings(device=index, channels=1, dtype="float32", samplerate=self.rate)
        except sd.PortAudioError:
            self.rate = int(device["default_samplerate"])
        self.peak = 0.0
        log.info("Opening microphone: %s via %s at %s Hz", device["name"], api, self.rate)
        try:
            self.mic = sd.InputStream(device=index, samplerate=self.rate, channels=1, dtype="float32",
                                      blocksize=int(self.rate / 10), callback=self._audio)
            self.q.put(("start", self.rate))
            self.mic.start()
        except Exception:
            self.cancel()
            raise

    def available_microphones(self):
        with self.devices_lock:
            if self.mic is None:
                sd._terminate()
                sd._initialize()
            names = sorted(microphone_devices(), key=str.casefold)
            try:
                default, _ = windows_default_microphone()
            except sd.PortAudioError:
                return names
            if default["name"] in names:
                names.remove(default["name"])
                names.insert(0, default["name"])
            return names

    @staticmethod
    def microphone_preference():
        try:
            return MIC_PREFERENCE.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""

    def set_microphone_preference(self, name):
        with self.devices_lock:
            MIC_PREFERENCE.write_text(name, encoding="utf-8")

    def _close_mic(self):
        with self.devices_lock:
            if self.mic is not None:
                mic, self.mic = self.mic, None
                try:
                    mic.stop()
                finally:
                    mic.close()
        self.levels.extend([0.0] * 11)

    def finish(self):
        time.sleep(TAIL_SECONDS)
        self._close_mic()
        log.info("Microphone peak: %.6f", self.peak)
        if self.peak < 0.0001:
            log.warning("Microphone is silent; check Windows input selection, mute and input volume")
        self.q.put(("stop", self.target_app))

    def cancel(self):
        self._close_mic()
        self.q.put(("cancel", None))

    def close(self):
        self._close_mic()
        self.q.put(("shutdown", None))
        self.worker.join(timeout=5)

    def _submit(self, segmenter, piece):
        bounds = segmenter.speech_bounds(piece)
        if bounds:
            self.asr.submit(self.session, piece[bounds[0]:bounds[1]])
            return 1
        return 0

    def _loop(self):
        segmenter = resampler = None
        pieces = samples = 0
        while True:
            cmd, arg = self.q.get()
            try:
                if cmd == "start":
                    self.session += 1
                    segmenter = asr.Segmenter()
                    resampler = soxr.ResampleStream(arg, SAMPLE_RATE, 1, dtype="float32") if arg != SAMPLE_RATE else None
                    pieces = samples = 0
                elif cmd == "audio" and segmenter is not None:
                    chunk = resampler.resample_chunk(arg) if resampler is not None else arg
                    samples += len(chunk)
                    for piece in segmenter.add(chunk):
                        pieces += self._submit(segmenter, piece)
                elif cmd == "shutdown":
                    return
                elif cmd == "stop" and segmenter is not None:
                    if resampler is not None:
                        tail = resampler.resample_chunk(np.zeros(0, np.float32), last=True)
                        for piece in segmenter.add(tail):
                            pieces += self._submit(segmenter, piece)
                    pieces += self._submit(segmenter, segmenter.flush())
                    log.info("Recorded %.1fs audio in %d speech piece(s)", samples / SAMPLE_RATE, pieces)
                    self.asr.end(self.session, arg)
                    segmenter = resampler = None
                elif cmd == "cancel" and segmenter is not None:
                    self.asr.cancel(self.session)
                    segmenter = resampler = None
            except Exception:
                log.exception("Recording pipeline error")
                if segmenter is not None:
                    self.asr.cancel(self.session)
                segmenter = resampler = None


# --------------------------------------------------------------------------- output

VK_CONTROL, VK_V, VK_CAPITAL, KEYUP = 0x11, 0x56, 0x14, 0x0002
clipboard_lock = threading.Lock()  # a file transcript copied mid-paste must not be overwritten by the restore


def paste(text):
    with clipboard_lock:
        try:
            previous = pyperclip.paste()
        except Exception:
            previous = ""
        pyperclip.copy(text)
        time.sleep(0.05)
        user32.keybd_event(VK_CONTROL, 0, 0, 0)
        user32.keybd_event(VK_V, 0, 0, 0)
        user32.keybd_event(VK_V, 0, KEYUP, 0)
        user32.keybd_event(VK_CONTROL, 0, KEYUP, 0)
        time.sleep(0.3)
        if previous:
            pyperclip.copy(previous)


def show_message(text):
    """Non-blocking message box on top of everything."""
    threading.Thread(target=user32.MessageBoxW, args=(None, text, "Dictation", 0x30 | 0x10000 | 0x40000),
                     daemon=True).start()  # MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST


def deliver_transcript(source, text):
    """Save a file transcript next to its source, copy it and open it in the default text editor."""
    saved = audio_files.save_transcript(source, text, TRANSCRIPTS)
    with clipboard_lock:
        pyperclip.copy(text)
    if saved:
        os.startfile(saved)
    else:
        show_message(f"The transcript of {Path(source).name} is on the clipboard, "
                     "but it could not be saved as a text file.")


# --------------------------------------------------------------------------- Caps Lock hook

WH_KEYBOARD_LL, WM_KEYDOWN, WM_SYSKEYDOWN, LLKHF_INJECTED = 13, 0x0100, 0x0104, 0x10
LRESULT = ctypes.c_ssize_t
HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
user32.SetWindowsHookExW.restype = wintypes.HHOOK
user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
user32.CallNextHookEx.restype = LRESULT
kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def hook_caps_lock(events):
    """Swallow physical Caps Lock presses and report them as 'down'/'up' events."""

    def run():
        held = False

        def proc(code, wparam, lparam):
            nonlocal held
            if code == 0:
                kb = ctypes.cast(lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if kb.vkCode == VK_CAPITAL and not kb.flags & LLKHF_INJECTED:
                    if wparam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                        if not held:  # ignore auto-repeat
                            held = True
                            events.put("down")
                    else:
                        held = False
                        events.put("up")
                    return 1
            return user32.CallNextHookEx(None, code, wparam, lparam)

        callback = HOOKPROC(proc)
        if not user32.SetWindowsHookExW(WH_KEYBOARD_LL, callback, kernel32.GetModuleHandleW(None), 0):
            log.error("SetWindowsHookEx failed: %s", ctypes.get_last_error())
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    threading.Thread(target=run, daemon=True).start()


def control_loop(events, recorder, status):
    while True:
        try:
            _control_loop(events, recorder, status)
            return
        except Exception:
            log.exception("Recording control failed; resetting for next Caps Lock press")
            status["listening"] = False
            try:
                recorder.cancel()
            except Exception:
                log.exception("Microphone reset failed")


def _control_loop(events, recorder, status):
    """Hold = push-to-talk. Double-tap = hands-free until the next press. Single tap = nothing."""
    mode, down_at, deadline, ignore_up = "idle", 0.0, None, False
    while True:
        try:
            timeout = max(0.0, deadline - time.time()) if mode == "tap_wait" else None
            ev = events.get(timeout=timeout)
        except queue.Empty:  # single short tap: discard
            recorder.cancel()
            mode, status["listening"] = "idle", False
            continue
        now = time.time()
        if ev == "shutdown":
            return
        if ev == "down":
            if mode == "idle":
                status["listening"] = True
                try:
                    recorder.start()
                except Exception:
                    log.exception("Microphone could not start; next Caps Lock press will retry")
                    status["listening"] = False
                    continue
                mode, down_at = "pressed", now
            elif mode == "tap_wait":
                mode, ignore_up = "latched", True
            elif mode == "latched":
                status["listening"] = False
                status["busy"] = True
                recorder.finish()
                mode, ignore_up = "idle", True
        elif ev == "up":
            if ignore_up:
                ignore_up = False
            elif mode == "pressed":
                if now - down_at >= HOLD_SECONDS:
                    status["listening"] = False
                    status["busy"] = True
                    recorder.finish()
                    mode = "idle"
                else:
                    mode, deadline = "tap_wait", now + DOUBLE_TAP_SECONDS


# --------------------------------------------------------------------------- overlay bar

gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
user32.CreateWindowExW.restype = wintypes.HWND
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
user32.LoadCursorW.restype = wintypes.HANDLE
user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       wintypes.DWORD, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, wintypes.UINT]
user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
user32.CreatePopupMenu.restype = wintypes.HMENU
user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, wintypes.HWND, wintypes.LPVOID]
user32.DestroyMenu.argtypes = [wintypes.HMENU]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                   ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]

shell32 = ctypes.WinDLL("shell32", use_last_error=True)
shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
shell32.DragQueryFileW.restype = wintypes.UINT
shell32.DragFinish.argtypes = [wintypes.HANDLE]

WM_DESTROY, WM_TIMER, WM_LBUTTONUP, WM_RBUTTONUP, WM_MOUSEACTIVATE = 0x0002, 0x0113, 0x0202, 0x0205, 0x0021
WM_LBUTTONDOWN, WM_DROPFILES = 0x0201, 0x0233
HWND_TOPMOST = wintypes.HWND(-1)
N_BARS = 11
PILL_SIZES = {"idle": (38, 8), "listening": (112, 32), "thinking": (112, 32), "drop": (128, 32), "file": (128, 32)}


def _ease(cur, target, k):
    return cur + (target - cur) * k


def dropped_files(hdrop):
    """Paths from a WM_DROPFILES handle, which is then released."""
    try:
        paths = []
        for i in range(shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)):
            size = shell32.DragQueryFileW(hdrop, i, None, 0) + 1
            buf = ctypes.create_unicode_buffer(size)
            shell32.DragQueryFileW(hdrop, i, buf, size)
            paths.append(buf.value)
        return paths
    finally:
        shell32.DragFinish(hdrop)


class Overlay:
    """Per-pixel-alpha layered window, rendered antialiased with Pillow at native DPI."""

    W, H = 180, 52  # logical canvas size (px at 100% scaling)
    SS = 3          # supersampling factor
    DOT_RADIUS = 5

    def __init__(self, status, recorder, ready, files=None):
        self.status, self.recorder, self.ready, self.files = status, recorder, ready, files
        self.pressed_here = False  # a mouse press that began on the bar is a click, not a file drag
        self.progress = 0.0
        self.font = None
        try:
            user32.SetProcessDpiAwarenessContext(wintypes.HANDLE(-4))  # per-monitor aware v2
        except Exception:
            pass
        self.scale = user32.GetDpiForSystem() / 96
        self.pw, self.ph = round(self.W * self.scale), round(self.H * self.scale)
        self.ui = tk.Tk()
        self.ui.withdraw()
        self.input_panel = None

        area = wintypes.RECT()
        user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0)  # SPI_GETWORKAREA
        self.work_area = area
        self.pos = wintypes.POINT((area.left + area.right - self.pw) // 2,
                                  area.bottom - self.ph - round(6 * self.scale))

        hinst = kernel32.GetModuleHandleW(None)
        self._proc = WNDPROC(self._wndproc)
        wc = WNDCLASSEXW(cbSize=ctypes.sizeof(WNDCLASSEXW), lpfnWndProc=self._proc, hInstance=hinst,
                         hCursor=user32.LoadCursorW(None, 32512), lpszClassName="NeuralDictationBar")
        user32.RegisterClassExW(ctypes.byref(wc))
        ex = 0x00080000 | 0x00000008 | 0x00000080 | 0x08000000  # LAYERED|TOPMOST|TOOLWINDOW|NOACTIVATE
        self.hwnd = user32.CreateWindowExW(ex, "NeuralDictationBar", "Dictation", 0x80000000,  # WS_POPUP
                                           self.pos.x, self.pos.y, self.pw, self.ph, None, None, hinst, None)

        screen = user32.GetDC(None)
        self.memdc = gdi32.CreateCompatibleDC(screen)
        user32.ReleaseDC(None, screen)
        bmi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=self.pw,
                               biHeight=-self.ph, biPlanes=1, biBitCount=32)
        self.bits = ctypes.c_void_p()
        dib = gdi32.CreateDIBSection(self.memdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        gdi32.SelectObject(self.memdc, dib)

        self.t0 = time.time()
        self.pill_w, self.pill_h = 38.0, 8.0
        self.bars = [0.0] * N_BARS
        self.content = 0.0
        self.mode = None
        self.render()
        user32.ShowWindow(self.hwnd, 4)  # SW_SHOWNOACTIVATE
        user32.SetTimer(self.hwnd, 1, 16, None)
        if self.files is not None:
            shell32.DragAcceptFiles(self.hwnd, True)

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_TIMER:
            try:
                self.render()
            except Exception:
                log.exception("render error")
            return 0
        if msg == WM_MOUSEACTIVATE:
            return 3  # MA_NOACTIVATE: clicking the bar never steals focus
        if msg == WM_DROPFILES:
            try:
                paths = dropped_files(wparam)
                log.info("%d file(s) dropped on the bar", len(paths))
                self.files.add(paths)
            except Exception:
                log.exception("File drop failed")
            return 0
        if msg == WM_LBUTTONDOWN:
            self.pressed_here = True
            return 0
        if msg == WM_LBUTTONUP:
            self.pressed_here = False
            x = ctypes.c_short(lparam & 0xffff).value / self.scale
            y = ctypes.c_short((lparam >> 16) & 0xffff).value / self.scale
            if math.hypot(x - self.dot_x, y - self.H / 2) <= self.DOT_RADIUS + 2:
                try:
                    self.toggle_input_panel()
                except Exception:
                    log.exception("Microphone input panel failed")
            return 0
        if msg == WM_RBUTTONUP:
            try:
                self.show_menu(hwnd)
            except Exception:
                log.exception("Dictation menu failed")
            return 0
        if msg == WM_DESTROY:
            self.ui.quit()
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def show_menu(self, hwnd):
        previous = user32.GetForegroundWindow()
        menu = user32.CreatePopupMenu()
        try:
            user32.AppendMenuW(menu, 0, 1, "Quit dictation")
            user32.AppendMenuW(menu, 0, 2, "Microphone input…")
            user32.AppendMenuW(menu, 0, 3, "Edit dictionary…")
            if self.files is not None:
                user32.AppendMenuW(menu, 0x0800, 0, None)  # MF_SEPARATOR
                user32.AppendMenuW(menu, 0, 4, "Transcribe audio file…")
                if self.files.busy:
                    user32.AppendMenuW(menu, 0, 5, "Cancel file transcription")
            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            user32.SetForegroundWindow(hwnd)
            command = user32.TrackPopupMenu(menu, 0x0100 | 0x0020, pt.x, pt.y, 0, hwnd, None)
            if command == 1:
                user32.DestroyWindow(hwnd)
            elif command == 2:
                self.toggle_input_panel(previous)
            elif command == 3:
                open_dictionary()
            elif command == 4:
                self.ui.after(0, self.pick_files)
            elif command == 5:
                self.files.cancel()
        finally:
            user32.DestroyMenu(menu)

    def pick_files(self):
        from tkinter import filedialog

        owner = tk.Toplevel(self.ui)
        owner.withdraw()
        owner.attributes("-topmost", True)
        try:
            paths = filedialog.askopenfilenames(
                parent=owner, title="Transcribe audio files",
                filetypes=[("Audio and video", MEDIA_TYPES), ("All files", "*.*")])
        finally:
            owner.destroy()
        if paths:
            self.files.add(list(paths))

    def dragging_over(self):
        """True while the mouse button is held over the bar by a drag that started elsewhere."""
        button = 0x02 if user32.GetSystemMetrics(23) else 0x01  # SM_SWAPBUTTON -> VK_RBUTTON
        if not user32.GetAsyncKeyState(button) & 0x8000:
            self.pressed_here = False
            return False
        if self.pressed_here or self.files is None:
            return False
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        return (self.pos.x <= pt.x < self.pos.x + self.pw) and (self.pos.y <= pt.y < self.pos.y + self.ph)

    @property
    def dot_x(self):
        return self.W / 2 + self.pill_w / 2 + 13

    def toggle_input_panel(self, previous=None):
        if self.input_panel is not None:
            self.close_input_panel()
            return
        self.previous_window = previous or user32.GetForegroundWindow()
        error = ""
        selected = ""
        choices = [""]
        try:
            selected = self.recorder.microphone_preference()
            choices.extend(self.recorder.available_microphones())
        except (sd.PortAudioError, OSError):
            log.exception("Could not list microphones")
            error = "Could not load microphone inputs."

        panel = self.input_panel = tk.Toplevel(self.ui)
        panel.withdraw()
        panel.overrideredirect(True)
        panel.attributes("-topmost", True, "-toolwindow", True)
        panel.title("Dictation microphone input")
        bg, border, foreground = "#0e0e10", "#454548", "#f3f3f4"
        card = tk.Frame(panel, bg=bg, highlightbackground=border, highlightthickness=1, padx=12, pady=10)
        card.pack(fill="both", expand=True)
        tk.Label(card, text="Input", fg=foreground, bg=bg, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        hint = tk.Label(card, text=error or "Choose your input device", fg="#b8b8bc", bg=bg,
                        font=("Segoe UI", 9))
        hint.pack(anchor="w", pady=(2, 7))
        rows = tk.Frame(card, bg="#1b1b1e")
        rows.pack(fill="both", expand=True)
        devices = tk.Listbox(rows, bg="#1b1b1e", fg=foreground, selectbackground="#404044",
                             selectforeground="#ffffff", font=("Segoe UI", 10), bd=0, highlightthickness=0,
                             activestyle="none", exportselection=False, height=min(len(choices), 6), width=46)
        devices.pack(side="left", fill="both", expand=True, padx=6, pady=4)
        devices.insert("end", "Windows default", *choices[1:])
        if len(choices) > 6:
            style = ttk.Style(panel)
            style.theme_use("clam")
            style.configure("Input.Vertical.TScrollbar", background="#454548", troughcolor="#1b1b1e",
                            bordercolor="#1b1b1e", arrowcolor=foreground, lightcolor="#454548",
                            darkcolor="#454548")
            scroll = ttk.Scrollbar(rows, style="Input.Vertical.TScrollbar", command=devices.yview)
            scroll.pack(side="right", fill="y")
            devices.configure(yscrollcommand=scroll.set)
        if selected in choices:
            index = choices.index(selected)
            devices.selection_set(index)
            devices.activate(index)
            devices.see(index)
        elif selected and not error:
            hint.configure(text="Saved microphone is unavailable. Choose an input.")

        def choose(event):
            if event.type == tk.EventType.ButtonRelease:
                index = devices.nearest(event.y)
                bounds = devices.bbox(index)
                if not bounds or not bounds[1] <= event.y < bounds[1] + bounds[3]:
                    return
            else:
                selection = devices.curselection()
                if not selection:
                    return
                index = selection[0]
            try:
                self.recorder.set_microphone_preference(choices[index])
            except OSError:
                log.exception("Could not save microphone preference")
                hint.configure(text="Could not save microphone selection.")
                return
            self.close_input_panel()

        devices.bind("<ButtonRelease-1>", choose)
        devices.bind("<Return>", choose)
        panel.bind("<Escape>", lambda _event: self.close_input_panel())

        def close_if_unfocused():
            if self.input_panel is panel and panel.focus_displayof() is None:
                self.close_input_panel(restore_focus=False)

        panel.bind("<FocusOut>", lambda _event: panel.after_idle(close_if_unfocused))
        panel.update_idletasks()
        width, height = panel.winfo_reqwidth(), panel.winfo_reqheight()
        x = self.pos.x + round(self.dot_x * self.scale) - width // 2
        x = max(self.work_area.left, min(x, self.work_area.right - width))
        y = max(self.work_area.top, self.pos.y - height)
        panel.geometry(f"{width}x{height}+{x}+{y}")
        panel.deiconify()
        panel.after_idle(devices.focus_force)

    def close_input_panel(self, restore_focus=True):
        panel, self.input_panel = self.input_panel, None
        panel.destroy()
        if restore_focus and self.previous_window:
            user32.SetForegroundWindow(self.previous_window)

    def render(self):
        s = self.status
        dropping = self.dragging_over()
        file_progress = s.get("file")
        mode = ("listening" if s["listening"] else "thinking" if s["busy"] else "drop" if dropping
                else "file" if file_progress is not None else "idle")
        if mode != self.mode:  # re-assert topmost when the state changes
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
            self.mode = mode
        active = mode != "idle"
        target_w, target_h = PILL_SIZES[mode]
        self.pill_w = _ease(self.pill_w, target_w, 0.22)
        self.pill_h = _ease(self.pill_h, target_h, 0.22)
        self.content = _ease(self.content, 1.0 if active else 0.0, 0.18)
        self.progress = _ease(self.progress, file_progress or 0.0, 0.15) if file_progress is not None else 0.0

        levels = list(self.recorder.levels)[-N_BARS:] if mode == "listening" else []
        for i in range(N_BARS):
            target = min(1.0, (levels[i] / 0.06) ** 0.6) if i < len(levels) else 0.0
            self.bars[i] = _ease(self.bars[i], target, 0.35 if target > self.bars[i] else 0.15)

        k = self.scale * self.SS
        size = (self.pw * self.SS, self.ph * self.SS)
        cx, cy = self.W / 2, self.H / 2
        w, h = self.pill_w, self.pill_h

        def box(x1, y1, x2, y2):
            return [x1 * k, y1 * k, x2 * k, y2 * k]

        shadow = Image.new("RGBA", size, (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle(
            box(cx - w / 2, cy - h / 2 + 2, cx + w / 2, cy + h / 2 + 2), radius=h / 2 * k,
            fill=(0, 0, 0, 110 if active else 70))
        dot, r = self.dot_x, self.DOT_RADIUS
        ImageDraw.Draw(shadow).ellipse(box(dot - r, cy - r + 2, dot + r, cy + r + 2), fill=(0, 0, 0, 85))
        img = shadow.filter(ImageFilter.GaussianBlur(4 * k))

        d = ImageDraw.Draw(img)
        lit = self.ready.is_set() or active
        d.rounded_rectangle(box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), radius=h / 2 * k,
                            fill=(14, 14, 16, 245 if active else 215),
                            outline=(255, 255, 255, 70 if lit else 30), width=max(1, round(k)))
        d.ellipse(box(dot - r, cy - r, dot + r, cy + r),
                  fill=(64, 64, 68, 245) if self.input_panel is not None else (14, 14, 16, 215),
                  outline=(255, 255, 255, 100 if lit else 65), width=max(1, round(k)))

        if mode == "file" and self.progress > 0.005:  # progress fills the pill from the left
            layer = Image.new("RGBA", size, (0, 0, 0, 0))
            fill = ImageDraw.Draw(layer)
            fill.rounded_rectangle(box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), radius=h / 2 * k,
                                   fill=(255, 255, 255, int(40 * self.content)))
            fill.rectangle([(cx - w / 2 + w * self.progress) * k, 0, size[0], size[1]], fill=(0, 0, 0, 0))
            img.alpha_composite(layer)

        a = int(255 * self.content)
        if a > 4 and mode in ("drop", "file"):
            if w > 116:
                if self.font is None:
                    try:
                        self.font = ImageFont.truetype("segoeui.ttf", round(11 * k))
                    except OSError:
                        self.font = ImageFont.load_default(round(11 * k))
                if mode == "drop":
                    label = "Drop to transcribe"
                elif not self.ready.is_set():
                    label = "Loading model…"
                else:
                    label = f"Transcribing {int(min(file_progress, 0.99) * 100)}%"
                d.text((cx * k, cy * k), label, font=self.font, fill=(255, 255, 255, a), anchor="mm")
        elif a > 4 and w > 60:
            if mode == "thinking":
                t = time.time() - self.t0
                for i in range(3):
                    phase = math.sin(t * 6 - i * 0.9) * 0.5 + 0.5
                    r = 2.2 + phase
                    x = cx + (i - 1) * 11
                    d.ellipse(box(x - r, cy - r, x + r, cy + r),
                              fill=(255, 255, 255, int(a * (0.35 + 0.65 * phase))))
            else:
                mid = (N_BARS - 1) / 2
                for i, v in enumerate(self.bars):
                    x = cx + (i - mid) * 6
                    envelope = 1 - abs(i - mid) / N_BARS
                    bh = 3 + v * 18 * (0.45 + 0.55 * envelope)
                    d.rounded_rectangle(box(x - 1.4, cy - bh / 2, x + 1.4, cy + bh / 2),
                                        radius=1.4 * k, fill=(255, 255, 255, a))

        img = img.resize((self.pw, self.ph), Image.LANCZOS)
        px = np.asarray(img, dtype=np.uint16)
        if dropping:
            # Fully transparent pixels let the mouse through. During a drag, make the whole bar
            # area catch the drop with an invisible alpha of 1.
            px = px.copy()
            np.maximum(px[..., 3], 1, out=px[..., 3])
        alpha = px[..., 3:4]
        bgra = np.concatenate([px[..., 2::-1] * alpha // 255, alpha], axis=2).astype(np.uint8)
        ctypes.memmove(self.bits, bgra.tobytes(), bgra.nbytes)

        blend = BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        user32.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(self.pos),
                                   ctypes.byref(wintypes.SIZE(self.pw, self.ph)), self.memdc,
                                   ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend), 2)  # ULW_ALPHA

    def run(self):
        try:
            self.ui.mainloop()
        finally:
            self.ui.destroy()


# --------------------------------------------------------------------------- main

def main():
    kernel32.CreateMutexW(None, False, "NeuralDictationEngine.SingleInstance")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return

    if user32.GetKeyState(VK_CAPITAL) & 1:  # turn Caps Lock off since we take over the key
        user32.keybd_event(VK_CAPITAL, 0, 0, 0)
        user32.keybd_event(VK_CAPITAL, 0, KEYUP, 0)

    ready = threading.Event()  # set once the speech model is on the GPU
    status = {"listening": False, "busy": False, "file": None}
    cleaner = cleanup.LocalCleaner(LLAMA_SERVER, LLM_MODEL)

    try:
        cleaner.start()  # launch now, then load the speech model while llama.cpp loads
    except Exception:
        log.exception("Local cleanup could not start")

    jobs = queue.Queue()
    closing = threading.Event()

    def output_worker():
        while True:
            raw, app = jobs.get()
            if closing.is_set():
                return
            try:
                if raw:
                    t0 = time.time()
                    vocabulary = load_vocabulary()
                    text = cleanup.clean_transcript(cleaner, raw, vocabulary, app)
                    text = asr.strip_prompt_echo(text, vocabulary)
                    log.info("Cleanup %.2fs (%s) -> %d chars", time.time() - t0, app[0] or "unknown app", len(text))
                    if text and not closing.is_set():
                        paste(text + " ")
            except Exception:
                if not closing.is_set():
                    log.exception("output error")
                    show_message("Dictation could not be inserted. See dictation.log for details.")
            finally:
                status["busy"] = not jobs.empty()

    def on_text(raw, app):
        jobs.put((raw, app))

    threading.Thread(target=output_worker, daemon=True).start()
    asr_worker = asr.ASRWorker(asr.QwenASR(ASR_DIR), load_vocabulary, on_text, ready)
    files = audio_files.FileTranscriber(asr_worker, status, deliver_transcript,
                                        lambda _source, message: show_message(message))
    recorder = Recorder(asr_worker)
    events = queue.Queue()
    hook_caps_lock(events)
    controller = threading.Thread(target=control_loop, args=(events, recorder, status), daemon=True)
    controller.start()

    log.info("started")
    try:
        Overlay(status, recorder, ready, files).run()
    finally:
        closing.set()
        events.put("shutdown")
        controller.join(timeout=3)
        files.close()
        try:
            recorder.close()
            asr_worker.close()
        finally:
            cleaner.stop()
            log.info("stopped")


if __name__ == "__main__":
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    try:
        main()
    except Exception:
        log.exception("fatal")
        sys.exit(1)
