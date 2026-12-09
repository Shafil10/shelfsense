"""Transcribe interview audio/video locally with Whisper large-v3 (faster-whisper). Nothing leaves the PC.

Usage (PowerShell, project root):
    python scripts/transcribe.py data/samples/nutricoco/interview/<file>          # language auto-detected
    python scripts/transcribe.py <file or folder> --language bn                    # force Bangla
    python scripts/transcribe.py <file> --translate                                # English translation instead
Options: --model (default large-v3), --cpu (no GPU), --beam 5.

Writes next to each input: <name>.txt (timestamped lines), <name>.srt (subtitles), <name>.json (segments + info).
The model (~3 GB) is downloaded once into HF_HOME (E:\\hf-cache). Audio is decoded by PyAV, so mp3/m4a/wav/ogg/opus
and video files (mp4/mov) all work without ffmpeg.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

MEDIA = {".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".flac", ".wma", ".amr", ".mp4", ".mov", ".mkv", ".webm", ".3gp"}


def cuda_dlls():
    """ctranslate2 needs cuBLAS 12 + cuDNN 9: reuse the DLLs that ship with our CUDA torch."""
    try:
        import torch
        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def load_audio(path, sr=16000):
    """Mono float32 at 16 kHz. Own decoder: faster-whisper 1.2.1 passes `metadata_errors` to av.open(), which
    PyAV 19 no longer accepts."""
    import av
    import numpy as np
    chunks = []
    with av.open(str(path)) as c:
        res = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in c.decode(audio=0):
            for f in res.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in res.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError(f"no audio track in {path}")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def stamp(t, srt=False):
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio/video files or folders")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--language", default=None, help="e.g. bn, en; default: detect")
    ap.add_argument("--translate", action="store_true", help="output English instead of the spoken language")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--beam", type=int, default=5)
    a = ap.parse_args()

    files = []
    for p in map(Path, a.inputs):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in MEDIA)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"not found: {p}")
    if not files:
        sys.exit("no audio/video files found")

    from faster_whisper import WhisperModel
    model = None
    if not a.cpu:
        cuda_dlls()
        try:
            model = WhisperModel(a.model, device="cuda", compute_type="int8_float16")  # ~2-3 GB: fits the 4 GB GPU
        except Exception as e:
            print(f"GPU not usable ({e}); using the CPU")
    if model is None:
        model = WhisperModel(a.model, device="cpu", compute_type="int8")

    for f in files:
        t0 = time.time()
        print(f"\n== {f.name}")
        segs, info = model.transcribe(load_audio(f), language=a.language, beam_size=a.beam,
                                      task="translate" if a.translate else "transcribe",
                                      vad_filter=True, condition_on_previous_text=False)
        print(f"language {info.language} (p={info.language_probability:.2f}), audio {info.duration:.0f} s")
        out, rows = [], []
        for s in segs:  # generator: transcription happens while iterating
            line = f"[{stamp(s.start)}] {s.text.strip()}"
            print(line, flush=True)
            out.append(line)
            rows.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                         "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3)})
        suffix = ".en" if a.translate else ""
        base = f.with_suffix("")
        Path(f"{base}{suffix}.txt").write_text(
            f"# {f.name}: Whisper {a.model}, language {info.language}, {info.duration:.0f} s. "
            "Machine transcript: check names, numbers and prices by ear.\n\n" + "\n".join(out) + "\n", encoding="utf-8")
        Path(f"{base}{suffix}.srt").write_text("".join(
            f"{i}\n{stamp(r['start'], True)} --> {stamp(r['end'], True)}\n{r['text']}\n\n" for i, r in enumerate(rows, 1)),
            encoding="utf-8")
        Path(f"{base}{suffix}.json").write_text(json.dumps(
            {"file": f.name, "model": a.model, "language": info.language, "language_probability": info.language_probability,
             "duration_sec": info.duration, "task": "translate" if a.translate else "transcribe", "segments": rows},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {base}{suffix}.txt  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
