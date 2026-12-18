"""Download the models and llama.cpp into cuda_storage/. Safe to re-run."""

import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "cuda_storage"
ASR_REPO = "Qwen/Qwen3-ASR-1.7B-hf"
ASR_DIR = STORE / "asr" / ASR_REPO.split("/")[1]
LLM_REPO = "unsloth/Qwen3.5-9B-GGUF"
LLM_REVISION = "99a1b2185534379e6e8b5ec869da25d3e7b3f73c"
LLM_MODEL = STORE / "llm" / "Qwen3.5-9B-Q4_K_M.gguf"
LLAMA_SERVER = STORE / "llama.cpp" / "llama-server.exe"
LLAMA_BUILD = "b12527"
LLAMA_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}"
LLAMA_ZIPS = (
    ("cudart-llama-bin-win-cuda-12.4-x64.zip",
     "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
    (f"llama-{LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip",
     "f20af58a627222ce63a863058576a494c5a38c9123fef84dc9b709008352bed5"),
)


def llama_cpp():
    target = LLAMA_SERVER.parent
    if LLAMA_SERVER.is_file() and (target / "cudart64_12.dll").is_file():
        print("llama.cpp: already present")
        return
    print(f"llama.cpp {LLAMA_BUILD} (CUDA 12.4):")
    STORE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STORE) as temp:
        staging = Path(temp)
        files = staging / "files"
        for name, sha256 in LLAMA_ZIPS:
            print(f"  Downloading {name}", flush=True)
            archive = staging / name
            with urlopen(f"{LLAMA_BASE}/{name}", timeout=60) as src, archive.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            with archive.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != sha256:
                    raise ValueError(f"Checksum does not match for {name}")
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(files)
            archive.unlink()
        target.mkdir(exist_ok=True)
        for path in files.iterdir():
            if path.name != LLAMA_SERVER.name:
                path.replace(target / path.name)
        (files / LLAMA_SERVER.name).replace(LLAMA_SERVER)


def qwen_asr():
    from huggingface_hub import snapshot_download

    print(f"{ASR_REPO} (about 4 GB):")
    snapshot_download(ASR_REPO, local_dir=ASR_DIR)
    print(f"  {ASR_DIR}")


def qwen_cleanup():
    from huggingface_hub import hf_hub_download

    if LLM_MODEL.is_file() and LLM_MODEL.stat().st_size == 5680522464:
        print("Qwen3.5-9B: already present")
        return
    print(f"{LLM_MODEL.name} (about 5.7 GB):")
    hf_hub_download(LLM_REPO, LLM_MODEL.name, revision=LLM_REVISION, local_dir=LLM_MODEL.parent)
    print(f"  {LLM_MODEL}")


if __name__ == "__main__":
    try:
        llama_cpp()
        qwen_asr()
        qwen_cleanup()
    except Exception as e:
        print(f"\nDownload failed: {e}")
        sys.exit(1)
    print("\nSpeech and cleanup models ready.")
