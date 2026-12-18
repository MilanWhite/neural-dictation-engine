# Neural Dictation Engine

Local dictation for Windows. Hold Caps Lock to talk and release it to paste.

## Requirements

- 64-bit Windows and Python 3.12
- NVIDIA GPU with at least 8 GB of VRAM
- 16 GB of system RAM for CPU cleanup

## Dictation flow

```mermaid
flowchart LR
    M["Microphone"] --> A["Qwen3-ASR 1.7B (GPU)"]
    A --> C["Qwen3.5-9B cleanup (CPU by default)"]
    C --> P["Paste into active app"]
```

## Run

Double-click these files in the project folder.

1. `setup.bat` installs the dependencies and downloads the models. Run it once.
2. `Start Dictation.vbs` starts the dictation bar.
3. `Stop Dictation.bat` stops dictation.
