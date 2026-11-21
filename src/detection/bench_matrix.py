"""Test every combination: detector x video quality x input size x runtime/device (supervisor's points 1-4).

Why: field staff film with cheap phones (low resolution, heavy WhatsApp compression), and the audit must run
on whatever computer the client has: any GPU (NVIDIA, AMD, Intel) or none, with no online GPU (Kaggle/Colab).

One runner for all runtimes, so pre- and post-processing are identical and only the runtime differs:
  frame -> (simulated phone quality) -> letterbox to a portrait input HxW -> model -> NMS -> boxes
Runtimes (each skipped if not available on this PC):
  torch-cpu, torch-cuda            PyTorch (NVIDIA only for the GPU)
  ort-cpu, ort-dml:<i>             ONNX Runtime; DirectML = any DirectX 12 GPU on Windows (NVIDIA, AMD, Intel)
  ov-cpu, ov-gpu:<i>               OpenVINO (Intel CPU and Intel integrated GPU; also lists other GPUs)

Parts:
  accuracy  every model x quality x input size, one runtime. With --labels (YOLO txt per frame, class 0 =
            product, human-corrected) it reports AP50, precision, recall and count error against the labels.
            Without labels it reports agreement with the same model at full quality and 1024 input
            (does the detector still find what it finds on the best input?), NOT accuracy.
  speed     every runtime x input size (x model architecture): median ms per frame incl. pre/post-processing,
            and agreement with torch-cpu (did the runtime change the boxes?).

Output: data/results/bench_accuracy.csv, bench_speed.csv, bench_matrix.json

Usage (project root, venv active):
  python -m src.detection.bench_matrix                                  # both parts, default models
  python -m src.detection.bench_matrix --part speed --arch yolo11n.pt yolo26n.pt   # + other nano models (speed)
  python -m src.detection.bench_matrix --labels datasets/shelfsense_yolo/labels/test
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import yaml

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # Ultralytics would pip-install plain onnxruntime over the
                                                    # DirectML build (it did once: a half-overwritten install)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
RESULTS = ROOT / "data" / "results"

# simulated phone quality: (name, scale of our 576x1024 WhatsApp frames, JPEG quality or None, blur kernel or None)
QUALITIES = [
    ("576p (ours)", 1.0, None, None),
    ("432p", 0.75, None, None),
    ("360p", 0.625, None, None),
    ("288p", 0.5, None, None),
    ("216p", 0.375, None, None),
    ("360p+JPEG20", 0.625, 20, None),
    ("576p+motion blur", 1.0, None, 9),
]
SIZES = [320, 480, 640, 800, 1024]
DEFAULT_MODELS = {"sku4k": "runs/detect/sku110k_v8n_4k/weights/best.pt",
                  "sku_zoom": "runs/detect/sku110k_v8n_zoom/weights/best.pt"}


# ---------------------------------------------------------------- image handling
def degrade(img, scale, jpeg=None, blur=None):
    """Make a frame look like it came from a worse phone: fewer pixels, stronger compression, motion blur."""
    if scale != 1.0:
        img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    if blur:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur               # horizontal smear, like panning along a shelf
        img = cv2.filter2D(img, -1, k)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def input_shape(size):
    """Portrait input (h, w): our frames are 9:16, so w = 9/16 h rounded to a multiple of 32 (less padding)."""
    return size, max(32, round(size * 9 / 16 / 32) * 32)


def letterbox(img, shape):
    h, w = img.shape[:2]
    r = min(shape[0] / h, shape[1] / w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((shape[0], shape[1], 3), 114, np.uint8)
    top, left = (shape[0] - nh) // 2, (shape[1] - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = out[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), r, left, top


def postprocess(pred, r, left, top, conf, iou=0.7, max_det=1000):
    """YOLOv8/11 raw output (1, 4 + classes, N) -> boxes x1y1x2y2 in the ORIGINAL frame's pixels + scores.
    YOLO26 exports end-to-end output (1, K, 6) = x1, y1, x2, y2, score, class, already without overlaps."""
    a = np.asarray(pred, dtype=np.float32)
    if a.ndim == 3 and a.shape[2] == 6:
        a = a[0][(a[0][:, 4] >= conf) & (a[0][:, 5] == 0)][:max_det]      # class 0 = product only
        boxes, scores = a[:, :4].copy(), a[:, 4].copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
        return boxes, scores
    p = torch.from_numpy(a)[0].T                                          # N x (4 + nc)
    scores = p[:, 4]          # class 0 = product (our models also have empty_gap; scored separately later)
    keep = scores >= conf
    p, scores = p[keep], scores[keep]
    if not len(p):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = torch.cat([xy - wh / 2, xy + wh / 2], 1)
    idx = torchvision.ops.nms(boxes, scores, iou)[:max_det]
    boxes, scores = boxes[idx].numpy(), scores[idx].numpy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
    return boxes, scores


# ---------------------------------------------------------------- runtimes
def export_onnx(weights, shape):
    """Fixed-shape ONNX next to the weights (weights/onnx/best_<h>x<w>.onnx); exported once, then reused."""
    from ultralytics import YOLO
    out = Path(weights).parent / "onnx" / f"{Path(weights).stem}_{shape[0]}x{shape[1]}.onnx"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        tmp = YOLO(weights).export(format="onnx", imgsz=shape, device="cpu", simplify=False, verbose=False)
        shutil.move(tmp, out)
    return out


class Runner:
    """Same interface for every runtime: __call__(x) -> raw output array (1, 4 + nc, N)."""

    def __init__(self, runtime, weights, shape):
        self.runtime = runtime
        kind, _, dev = runtime.partition(":")
        if kind.startswith("torch"):
            from ultralytics import YOLO
            self.device = "cuda" if kind == "torch-cuda" else "cpu"
            self.model = YOLO(weights).model.fuse().eval().to(self.device)
            self.fn = self._torch
        elif kind.startswith("ort"):
            import onnxruntime as ort
            path = str(export_onnx(weights, shape))
            so = ort.SessionOptions()
            so.log_severity_level = 3
            if kind == "ort-dml":
                so.enable_mem_pattern = False                    # required by the DirectML provider
                providers = [("DmlExecutionProvider", {"device_id": int(dev or 0)})]
            else:
                providers = ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(path, so, providers=providers)
            self.name = self.sess.get_inputs()[0].name
            self.fn = lambda x: self.sess.run(None, {self.name: x})[0]
        elif kind.startswith("ov"):
            import openvino as ov
            core = ov.Core()
            device = "CPU" if kind == "ov-cpu" else f"GPU.{dev or 0}"
            self.compiled = core.compile_model(str(export_onnx(weights, shape)), device)
            self.fn = lambda x: self.compiled(x)[0]
        else:
            raise ValueError(runtime)

    @torch.no_grad()
    def _torch(self, x):
        y = self.model(torch.from_numpy(x).to(self.device))
        y = y[0] if isinstance(y, (list, tuple)) else y
        return y.float().cpu().numpy()

    def __call__(self, x):
        return self.fn(x)


def available_runtimes():
    rts = ["torch-cpu"] + (["torch-cuda"] if torch.cuda.is_available() else [])
    names = {}
    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        rts.append("ort-cpu")
        if "DmlExecutionProvider" in provs:
            for i, n in enumerate(gpu_names_dxgi()):
                rts.append(f"ort-dml:{i}")
                names[f"ort-dml:{i}"] = n
    except ImportError:
        pass
    try:
        import openvino as ov
        core = ov.Core()
        for d in core.available_devices:
            rt = "ov-cpu" if d == "CPU" else "ov-gpu:" + d.split(".")[-1] if "." in d else "ov-gpu:0"
            rts.append(rt)
            names[rt] = core.get_property(d, "FULL_DEVICE_NAME")
    except ImportError:
        pass
    names["torch-cpu"] = names["ort-cpu"] = cpu_name()
    if torch.cuda.is_available():
        names["torch-cuda"] = torch.cuda.get_device_name(0)
    names.setdefault("ov-cpu", names["torch-cpu"])
    return rts, names


def gpu_names_dxgi():
    """GPU names in DirectML device_id order = DXGI adapter order (IDXGIFactory1::EnumAdapters1), software
    adapters ("Microsoft Basic Render Driver") left out."""
    try:
        import ctypes
        from ctypes import wintypes

        class DESC1(ctypes.Structure):
            _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", wintypes.UINT),
                        ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", ctypes.c_int64),
                        ("Flags", wintypes.UINT)]

        iid = (ctypes.c_byte * 16).from_buffer_copy(          # IID_IDXGIFactory1 770aae78-f26f-4dba-a829-253c83d1b387
            bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387"))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            raise OSError("CreateDXGIFactory1")
        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        names, i = [], 0
        while True:
            adapter = ctypes.c_void_p()
            if enum1(factory, i, ctypes.byref(adapter)) != 0:
                break
            avt = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            d = DESC1()
            ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DESC1))(avt[10])(adapter, ctypes.byref(d))
            if not d.Flags & 2:                              # DXGI_ADAPTER_FLAG_SOFTWARE
                names.append(d.Description)
            i += 1
        return names
    except Exception:
        return ["GPU 0"]


def cpu_name():
    try:
        import subprocess
        return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "CPU"


# ---------------------------------------------------------------- scoring
def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    return torchvision.ops.box_iou(torch.from_numpy(a), torch.from_numpy(b)).numpy()


def match(pred, scores, truth, thr=0.5):
    """Greedy matching by score: returns a true-positive flag per prediction (sorted by score)."""
    order = np.argsort(-scores)
    pred, scores = pred[order], scores[order]
    ious = iou_matrix(pred, truth)
    used = np.zeros(len(truth), bool)
    tp = np.zeros(len(pred), bool)
    for i in range(len(pred)):
        if not len(truth):
            break
        cand = np.where(~used & (ious[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            used[j], tp[i] = True, True
    return tp, scores


def ap50(tp_list, score_list, n_truth):
    """VOC-style all-point AP over all frames together."""
    if n_truth == 0:
        return float("nan")
    tp = np.concatenate(tp_list) if tp_list else np.zeros(0, bool)
    sc = np.concatenate(score_list) if score_list else np.zeros(0)
    order = np.argsort(-sc)
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_truth
    prec = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def read_labels(path, w, h):
    if not path.exists():
        return np.zeros((0, 4), np.float32)
    rows = [l.split() for l in path.read_text().splitlines() if l.split() and l.split()[0] == "0"]
    b = np.array([[float(v) for v in r[1:5]] for r in rows], np.float32).reshape(-1, 4)
    out = np.empty_like(b)
    out[:, 0], out[:, 2] = (b[:, 0] - b[:, 2] / 2) * w, (b[:, 0] + b[:, 2] / 2) * w
    out[:, 1], out[:, 3] = (b[:, 1] - b[:, 3] / 2) * h, (b[:, 1] + b[:, 3] / 2) * h
    return out


def score_config(preds, truths, count_conf):
    """preds: list of (boxes, scores) at low conf; truths: list of boxes in the same frame coordinates."""
    tps, scs, n_truth = [], [], 0
    tp_c = fp_c = fn_c = 0
    count_err = []
    for (b, s), t in zip(preds, truths):
        tp, ss = match(b, s, t)
        tps.append(tp)
        scs.append(ss)
        n_truth += len(t)
        k = ss >= count_conf
        tp_c += int(tp[k].sum())
        fp_c += int((~tp[k]).sum())
        fn_c += len(t) - int(tp[k].sum())
        count_err.append(abs(int(k.sum()) - len(t)))
    p = tp_c / max(tp_c + fp_c, 1)
    r = tp_c / max(tp_c + fn_c, 1)
    return {"AP50": round(ap50(tps, scs, n_truth), 3), "precision": round(p, 3), "recall": round(r, 3),
            "F1": round(2 * p * r / max(p + r, 1e-9), 3), "count_MAE": round(float(np.mean(count_err)), 1),
            "true_per_frame": round(n_truth / max(len(truths), 1), 1)}


# ---------------------------------------------------------------- parts
def run_accuracy(args, cfg, frames, runtime):
    det = cfg["detection"]
    count_conf = det["count_conf"]
    rows = []
    for mname, weights in args.models.items():
        runners = {s: Runner(runtime, weights, input_shape(s)) for s in args.sizes}
        cache = {}
        for qname, scale, jpeg, blur in args.qualities:
            for size in args.sizes:
                preds = []
                for f in frames:
                    img = cv2.imread(str(f))
                    small = degrade(img, scale, jpeg, blur)
                    x, r, left, top = letterbox(small, input_shape(size))
                    b, s = postprocess(runners[size](x), r, left, top, conf=0.05, max_det=det["max_det"])
                    b = b / scale                           # back to full-frame pixels for comparison
                    preds.append((b, s))
                cache[(qname, size)] = preds
                print(f"  {mname:9s} {qname:17s} {size:5d}: {np.median([int((s >= count_conf).sum()) for _, s in preds]):.0f} boxes/frame (median)")
        for (qname, size), preds in cache.items():
            if args.labels:
                truths = []
                for f in frames:
                    im = cv2.imread(str(f))
                    truths.append(read_labels(Path(args.labels) / f"{f.stem}.txt", im.shape[1], im.shape[0]))
                mode = "labels"
            else:                                            # reference: this model, full quality, 1024 input
                ref = cache[(args.qualities[0][0], max(args.sizes))]
                truths = [b[s >= count_conf] for b, s in ref]
                mode = "agreement with own best input"
            row = {"model": mname, "quality": qname, "input": f"{input_shape(size)[0]}x{input_shape(size)[1]}",
                   "scored_against": mode,
                   "boxes_per_frame": float(np.median([int((s >= count_conf).sum()) for _, s in preds]))}
            row.update(score_config(preds, truths, count_conf))
            rows.append(row)
    return rows


def run_speed(args, frames, runtimes, names):
    rows = []
    imgs = [cv2.imread(str(f)) for f in frames[: args.n_speed]]
    models = {"v8n (ours, SKU 4k)": args.models[next(iter(args.models))]}
    for a in args.arch:
        models[Path(a).stem + " (COCO, speed only)"] = a
    for mname, weights in models.items():
        for size in args.sizes:
            shape = input_shape(size)
            ref_counts = None
            for rt in runtimes:
                try:
                    run = Runner(rt, weights, shape)
                    xs = [letterbox(im, shape) for im in imgs]
                    for x, *_ in xs[:3]:
                        run(x)                                     # warm-up (first DirectML/OpenVINO runs compile)
                    ms, counts = [], []
                    for im in imgs:
                        t = time.perf_counter()
                        x, r, left, top = letterbox(im, shape)
                        b, s = postprocess(run(x), r, left, top, conf=0.30)
                        ms.append((time.perf_counter() - t) * 1000)
                        counts.append(len(b))
                    if ref_counts is None:
                        ref_counts = counts
                    diff = float(np.mean(np.abs(np.array(counts) - np.array(ref_counts))))
                    row = {"model": mname, "input": f"{shape[0]}x{shape[1]}", "runtime": rt,
                           "device": names.get(rt, ""), "median_ms": round(statistics.median(ms), 1),
                           "fps": round(1000 / statistics.median(ms), 1),
                           "mean_box_count_diff_vs_first": round(diff, 2), "error": ""}
                except Exception as e:  # a runtime that cannot run this model is a result too
                    row = {"model": mname, "input": f"{shape[0]}x{shape[1]}", "runtime": rt,
                           "device": names.get(rt, ""), "median_ms": "", "fps": "",
                           "mean_box_count_diff_vs_first": "", "error": f"{type(e).__name__}: {str(e)[:120]}"}
                print(f"  {mname:28s} {row['input']:9s} {rt:10s} {row['median_ms']!s:>7} ms  {row['error']}")
                rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["accuracy", "speed", "both"], default="both")
    ap.add_argument("--frames", default=str(ROOT / "data" / "annotation_batch" / "test"))
    ap.add_argument("--labels", help="folder of human-corrected YOLO labels for these frames")
    ap.add_argument("--model", action="append", help="name=weights (repeatable); default sku4k + sku_zoom")
    ap.add_argument("--arch", nargs="*", default=[], help="extra nano models for the speed part, e.g. yolo11n.pt")
    ap.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    ap.add_argument("--runtime", default=None, help="runtime for the accuracy part (default: fastest GPU one)")
    ap.add_argument("--runtimes", nargs="*", help="runtimes for the speed part (default: all available)")
    ap.add_argument("--n-speed", type=int, default=20)
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    args.models = dict(m.split("=", 1) for m in args.model) if args.model else DEFAULT_MODELS
    args.qualities = QUALITIES
    frames = sorted(Path(args.frames).glob("*.jpg"))
    rts, names = available_runtimes()
    print("runtimes:", {r: names.get(r, "") for r in rts})
    tag = f"_{args.tag}" if args.tag else ""
    summary = {"frames": len(frames), "frames_dir": str(Path(args.frames)), "runtimes": {r: names.get(r, "") for r in rts},
               "qualities": [q[0] for q in QUALITIES], "sizes": args.sizes, "models": args.models}

    if args.part in ("accuracy", "both"):
        rt = args.runtime or ("torch-cuda" if "torch-cuda" in rts else "torch-cpu")
        print(f"accuracy part on {rt}")
        rows = run_accuracy(args, cfg, frames, rt)
        write_csv(RESULTS / f"bench_accuracy{tag}.csv", rows)
        summary["accuracy_runtime"] = rt
        summary["accuracy_scored_against"] = rows[0]["scored_against"] if rows else ""
    if args.part in ("speed", "both"):
        print("speed part")
        rows = run_speed(args, frames, args.runtimes or rts, names)
        write_csv(RESULTS / f"bench_speed{tag}.csv", rows)
    (RESULTS / f"bench_matrix{tag}.json").write_text(json.dumps(summary, indent=2))
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
