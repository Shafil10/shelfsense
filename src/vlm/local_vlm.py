"""Brand reading with a LOCAL vision model (Ollama): no Kaggle / Colab GPU needed (supervisor's point 2).

The Sprint 3/4 VLM (Qwen2-VL-2B, fp16, transformers) needs a CUDA GPU with enough memory; the client's PC
will not have one, and an audit cannot wait for an online notebook. Ollama runs quantised (4-bit) vision
models on any computer: on the CPU, or on an NVIDIA / AMD GPU / Apple chip when there is one. Same crops,
same question as src/vlm/crop_brands.py, so the answers are directly comparable.

Steps:
  ask    every crop in data/crops/ -> data/results/crop_vlm_answers_<model>.jsonl (resumable), same format
         as crop_vlm_answers.jsonl; --cpu forces CPU only (num_gpu 0) to time a computer without a GPU
  then   python -m src.vlm.ocr_brands score --vlm data/results/crop_vlm_answers_<model>.jsonl --tag <model>

Usage (project root, venv active, Ollama running: start_assistant.bat):
  E:\\tools\\ollama\\ollama.exe pull qwen2.5vl:3b
  python -m src.vlm.local_vlm ask --model qwen2.5vl:3b
  python -m src.vlm.local_vlm ask --model gemma3:4b --cpu --limit 20
"""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import yaml

from src.vlm.crop_brands import CROP_PROMPT, CROPS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def safe(model):
    return model.replace(":", "_").replace("/", "_")


def ask_ollama(url, model, prompt, image_path, cpu, timeout, max_tokens):
    body = {"model": model, "prompt": prompt, "images": [base64.b64encode(Path(image_path).read_bytes()).decode()],
            "stream": False, "format": "json", "keep_alive": "10m",
            "options": {"temperature": 0, "num_predict": max_tokens, **({"num_gpu": 0} if cpu else {})}}
    req = urllib.request.Request(url.rstrip("/") + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(args):
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))["assistant"]
    url = args.url or cfg["url"]
    out = ROOT / "data" / "results" / f"crop_vlm_answers_{safe(args.model)}{'_cpu' if args.cpu else ''}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["item"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    crops = sorted(CROPS.glob("c*.jpg"))[: args.limit or None]
    print(f"{len(crops)} crops, {len(done)} already answered -> {out}")
    with open(out, "a", encoding="utf-8") as f:
        for p in crops:
            if p.name in done:
                continue
            t = time.time()
            try:
                r = ask_ollama(url, args.model, CROP_PROMPT, p, args.cpu, args.timeout, args.max_tokens)
                answer, err = r.get("response", ""), ""
            except Exception as e:   # a timeout is a result too (the crop gets no brand)
                answer, err = "", f"{type(e).__name__}: {e}"
            secs = round(time.time() - t, 2)
            f.write(json.dumps({"mode": "crop", "item": p.name, "answer": answer, "seconds": secs,
                                "model": args.model, "device": "cpu" if args.cpu else "auto", "error": err},
                               ensure_ascii=False) + "\n")
            f.flush()
            # ascii(): Thai/Bangla answers crashed the Windows console (cp1252) and with it the whole run
            print(f"{p.name} {secs:6.1f} s  {ascii(answer[:60])} {err}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ask"])
    ap.add_argument("--model", default="qwen2.5vl:3b")
    ap.add_argument("--cpu", action="store_true", help="force CPU only (as on a PC without a usable GPU)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N crops (CPU timing)")
    ap.add_argument("--url", help="Ollama address (default: assistant.url in the config)")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=40, help='a {"brand": ...} answer needs < 20 tokens')
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    {"ask": ask}[args.step](args)


if __name__ == "__main__":
    main()
