"""
demo_live_ghostnet_onnx.py
GhostNet CACNet live demo — Raspberry Pi 5 optimised

Changes vs laptop version
─────────────────────────
• PyTorch + einops completely removed; post-processing is pure NumPy
  → no 5-10 s startup delay, lighter per-frame CPU usage
• Hailo-8L (AI HAT+ / PCIe) supported via HailoRT when a .hef model is provided
  → 13 TOPS on-device inference, CPU is free for post-processing & UI
• Falls back to ONNX Runtime (CPU) automatically when Hailo is absent

Hardware assumptions
────────────────────
• Raspberry Pi 5 (BCM2712, 4 GB RAM recommended)
• Optional: Raspberry Pi AI HAT+ (Hailo-8L, 13 TOPS) on PCIe FFC slot
  - Requires HailoRT ≥ 4.19 and model compiled to .hef
  - Compile guide: https://developer.hailo.ai/developer-zone/documentation/
• Camera: USB webcam OR Pi Camera Module via /dev/video0 (V4L2)

Quick start
───────────
# CPU / ONNX only (no HAT):
python demo_live/demo_live_ghostnet_onnx.py \\
    --model ptq/onnx/ghostnet/ghostnet_best-FCDB_iou_full.onnx

# Hailo-8L (AI HAT+):
python demo_live/demo_live_ghostnet_onnx.py \\
    --hef-model ptq/hailo/ghostnet_best.hef
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from datetime import datetime
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# ── Optional Hailo import (graceful fallback) ─────────────────────────────────
try:
    import hailo_platform as hp
    _HAILO_AVAILABLE = True
except ImportError:
    _HAILO_AVAILABLE = False

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "rule of thirds", "vertical", "horizontal", "diagonal",
    "curved", "triangle", "center", "symmetric", "pattern",
]

INPUT_W = 224
INPUT_H = 224

# ── UI design tokens ──────────────────────────────────────────────────────────
C_BG     = (15,  15,  15)
C_ACCENT = (0,  210, 170)
C_WHITE  = (230, 230, 230)
C_MUTED  = (120, 120, 120)
C_ORANGE = (40,  160, 255)
C_BOX    = (0,  210, 170)
PANEL_A  = 0.55


# ═══════════════════════════════════════════════════════════════════════════════
#  PURE-NUMPY POST-PROCESSING  (replaces torch OnnxPostProcess entirely)
# ═══════════════════════════════════════════════════════════════════════════════

def _pixel_shuffle(x: np.ndarray, r: int) -> np.ndarray:
    """
    NumPy equivalent of torch.nn.functional.pixel_shuffle.

    Input  : (B, C·r², H, W)
    Output : (B, C, H·r, W·r)

    Channel packing matches PyTorch: output[b,c, h·r+rh, w·r+rw]
                                     = input[b, c·r²+rh·r+rw, h, w]
    """
    B, Cr2, H, W = x.shape
    C = Cr2 // (r * r)
    # [B, C, r, r, H, W]  →  [B, C, H, r, W, r]  →  [B, C, H·r, W·r]
    x = x.reshape(B, C, r, r, H, W)
    x = x.transpose(0, 1, 4, 2, 5, 3)
    return np.ascontiguousarray(x.reshape(B, C, H * r, W * r))


def _grid_sample_bilinear(feat: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    NumPy equivalent of F.grid_sample(feat, grid, mode='bilinear',
                                       align_corners=True).

    feat : (B, C, H, W)   — feature map to sample from
    grid : (B, Hg, Wg, 2) — normalised coords in [-1, 1]
                             grid[...,0] → W-axis, grid[...,1] → H-axis
    Returns (B, C, Hg, Wg)
    """
    B, C, H, W = feat.shape

    # Denormalise to pixel coordinates (align_corners=True)
    px = (grid[..., 0] + 1.0) * (W - 1) * 0.5   # (B, Hg, Wg)
    py = (grid[..., 1] + 1.0) * (H - 1) * 0.5

    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)

    # Bilinear weights
    wx1 = (px - x0).astype(np.float32)
    wy1 = (py - y0).astype(np.float32)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    # Clamp corner indices
    x0c = np.clip(x0,     0, W - 1)
    x1c = np.clip(x0 + 1, 0, W - 1)
    y0c = np.clip(y0,     0, H - 1)
    y1c = np.clip(y0 + 1, 0, H - 1)

    b = np.arange(B)[:, None, None]   # (B, 1, 1) — broadcasts over (B, Hg, Wg)

    out = np.empty((B, C, *grid.shape[1:3]), dtype=np.float32)
    for c in range(C):
        f = feat[:, c]                  # (B, H, W)
        out[:, c] = (wy0 * wx0 * f[b, y0c, x0c]
                   + wy0 * wx1 * f[b, y0c, x1c]
                   + wy1 * wx0 * f[b, y1c, x0c]
                   + wy1 * wx1 * f[b, y1c, x1c])
    return out


class OnnxPostProcessNumpy:
    """
    Drop-in replacement for the original torch.nn.Module OnnxPostProcess.
    All buffers are precomputed in __init__ as float32 NumPy arrays so that
    forward() is pure NumPy — no torch, no einops, no GIL-heavy imports.

    Shape trace (anchor_stride=8, image_size=224×224)
    ───────────────────────────────────────────────────
    num_anchors    = (16//8)² = 4
    upscale_factor = 4//2     = 2
    feat_shape     = (14, 14)

    all_anchors (buffer) : (1, 28, 28, 2)   — after pixel_shuffle
    grid        (buffer) : (1, 28, 28, 2)   — normalised KCM sampling grid

    forward inputs
      offsets : (1, 16, 14, 14)  — 4 anchors × 4 coords × 14×14 feat map
      kcm     : (1,  1, H,  W )  — key-content map from model

    forward output : (1, 4)  — predicted crop box [x1,y1,x2,y2] in 224-space
    """

    def __init__(self, anchor_stride: int = 8,
                 image_size: Tuple[int, int] = (224, 224)) -> None:
        self.num_anchors    = (16 // anchor_stride) ** 2   # 4
        self.upscale_factor = self.num_anchors // 2        # 2
        r = self.upscale_factor

        # ── Build anchor centres (mirrors generate_anchors + shift) ──────────
        p = np.array([2 + i * 4 for i in range(16 // anchor_stride)],
                     dtype=np.float32)               # [2., 6.]  for stride=8

        # Same loop order as the original generate_anchors():
        #   for i in range(len(p_w)):          ← outer → axis-0 of anchors
        #     for j in range(len(p_h)):        ← inner → axis-1
        #       anchors[k, 0] = p_h[i]
        #       anchors[k, 1] = p_w[j]
        anchors = np.array([[p[i], p[j]]
                            for i in range(len(p))
                            for j in range(len(p))],
                           dtype=np.float32)         # (num_anchors=4, 2)

        feat_h = image_size[0] // 16   # 14
        feat_w = image_size[1] // 16   # 14

        # shift(): (num_anchors, feat_h, feat_w, 2)
        sw = np.arange(feat_h, dtype=np.float32) * 16
        sh = np.arange(feat_w, dtype=np.float32) * 16
        grid_sw, grid_sh = np.meshgrid(sw, sh, indexing="ij")
        shifts = np.stack([grid_sw, grid_sh], axis=-1)         # (14, 14, 2)

        # broadcast: (4,1,1,2) + (1,14,14,2) → (4,14,14,2)
        all_anchors = anchors[:, None, None, :] + shifts[None]

        # unsqueeze batch dim → (1, 4, 14, 14, 2)
        all_anchors = all_anchors[None]

        # pixel_shuffle on each axis: (1, 4, 14, 14) → (1, 1, 28, 28)
        ax = _pixel_shuffle(all_anchors[..., 0], r)
        ay = _pixel_shuffle(all_anchors[..., 1], r)

        # (1, 1, 28, 28) × 2  →  stack last  →  squeeze channel
        # shape: (1, 28, 28, 2)
        self.all_anchors: np.ndarray = np.stack(
            [ax[:, 0], ay[:, 0]], axis=-1)

        # ── Normalised sampling grid for KCM ─────────────────────────────────
        half_h = image_size[0] / 2.0   # 112.0
        half_w = image_size[1] / 2.0
        gx = (self.all_anchors[..., 0] - half_h) / half_h
        gy = (self.all_anchors[..., 1] - half_w) / half_w
        self.grid: np.ndarray = np.stack([gx, gy], axis=-1)   # (1, 28, 28, 2)

    def forward(self, offsets: np.ndarray, kcm: np.ndarray) -> np.ndarray:
        """
        offsets : (B, num_anchors*4, feat_h, feat_w)
        kcm     : (B, 1, H, W)
        returns : (B, 4)  weighted crop box  [x1,y1,x2,y2]
        """
        B = offsets.shape[0]
        n = self.num_anchors   # 4
        r = self.upscale_factor

        fh, fw = offsets.shape[2], offsets.shape[3]

        # einops "b (n c) h w -> b n h w c"  with n=4, c=4
        #   → reshape(B, n, c, fh, fw) then transpose c to last
        off = offsets.reshape(B, n, 4, fh, fw).transpose(0, 1, 3, 4, 2)
        # shape: (B, 4, 14, 14, 4)

        # pixel_shuffle each coordinate channel independently
        # off[..., i] : (B, 4, 14, 14)  →  (B, 1, 28, 28)
        coords = [_pixel_shuffle(off[..., i], r) for i in range(4)]
        # stack on last axis, squeeze channel dim → (B, 28, 28, 4)
        off_ps = np.stack(coords, axis=-1)[:, 0]

        # Add precomputed anchor centres
        regression = np.empty_like(off_ps)
        regression[..., 0::2] = off_ps[..., 0::2] + self.all_anchors[..., 0:1]
        regression[..., 1::2] = off_ps[..., 1::2] + self.all_anchors[..., 1:2]

        # Sample KCM at anchor positions via bilinear interpolation
        grid = np.repeat(self.grid, B, axis=0)                   # (B,28,28,2)
        sampled = _grid_sample_bilinear(kcm.astype(np.float32),
                                        grid)                     # (B,1,28,28)

        # Stable softmax weights over all 28×28 = 784 positions
        flat = sampled.reshape(B, -1).astype(np.float64)
        flat -= flat.max(axis=1, keepdims=True)
        np.exp(flat, out=flat)
        flat /= flat.sum(axis=1, keepdims=True)
        reg_weight = flat.reshape(B, -1, 1).astype(np.float32)   # (B, 784, 1)

        # Weighted sum → final box prediction
        reg_flat = regression.reshape(B, -1, 4)                   # (B, 784, 4)
        return np.sum(reg_weight * reg_flat, axis=1)              # (B, 4)


# Module-level singleton — instantiated once, no torch startup cost
POST_PROCESS = OnnxPostProcessNumpy(anchor_stride=8,
                                    image_size=(INPUT_H, INPUT_W))


# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE BACKENDS
# ═══════════════════════════════════════════════════════════════════════════════

class _ONNXBackend:
    """ONNX Runtime on CPU — always available."""

    def __init__(self, model_path: str) -> None:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Pi 5 has 4 cores; keep 2 intra-op to leave headroom for UI + V4L2
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            model_path, sess_options=so,
            providers=["CPUExecutionProvider"])
        self._input_name  = self._sess.get_inputs()[0].name
        self._output_names = [o.name for o in self._sess.get_outputs()]
        print(f"[Backend] ONNX Runtime (CPU)  — {model_path}")

    def run(self, x: np.ndarray) -> List[np.ndarray]:
        return self._sess.run(None, {self._input_name: x})

    @property
    def output_names(self) -> List[str]:
        return self._output_names


class _HailoBackend:
    """
    Hailo-8L via HailoRT (AI HAT+, PCIe on Pi 5).

    Requirements
    ────────────
    • Raspberry Pi AI HAT+ attached to the Pi 5 PCIe FFC connector
    • HailoRT ≥ 4.19  (install from Hailo Developer Zone, not PyPI)
    • Model compiled to .hef:
        hailomz compile ghostnet_v1_0 \\
            --hw-arch hailo8l \\
            --ckpt ghostnet_best.onnx

    Output name matching
    ────────────────────
    Hailo layer names after compilation may differ from ONNX output names.
    _OUTPUT_MAP maps canonical names (logits/kcm/offsets) to likely
    layer name fragments — adjust if your .hef uses different names.
    """

    _OUTPUT_MAP = {
        "logits":  ["logits", "cls", "class"],
        "kcm":     ["kcm", "key_content", "attention"],
        "offsets": ["offsets", "regression", "reg"],
    }

    def __init__(self, hef_path: str) -> None:
        if not _HAILO_AVAILABLE:
            raise RuntimeError(
                "hailo_platform not installed.\n"
                "Install HailoRT from https://developer.hailo.ai/")

        self._vdevice = hp.VDevice()
        hef = hp.HEF(hef_path)

        cfg = hp.ConfigureParams.create_from_hef(
            hef, interface=hp.HailoStreamInterface.PCIe)
        ngs           = self._vdevice.configure(hef, cfg)
        self._ng      = ngs[0]
        self._ng_params = self._ng.create_params()

        self._in_params  = hp.InputVStreamParams.make(
            self._ng, format_type=hp.FormatType.FLOAT32)
        self._out_params = hp.OutputVStreamParams.make(
            self._ng, format_type=hp.FormatType.FLOAT32)

        self._in_info   = hef.get_input_vstream_infos()[0]
        self._out_infos = hef.get_output_vstream_infos()

        self._output_names = self._map_output_names()
        print(f"[Backend] Hailo-8L (PCIe)  — {hef_path}")
        print(f"          Output mapping  : {self._output_names}")

    def _map_output_names(self) -> List[str]:
        """
        Try to match each Hailo output layer to logits / kcm / offsets.
        Falls back to original layer name if no fragment matches.
        """
        result = []
        for info in self._out_infos:
            hname = info.name
            canonical = hname
            for key, frags in self._OUTPUT_MAP.items():
                if any(f in hname.lower() for f in frags):
                    canonical = key
                    break
            result.append(canonical)
        return result

    def run(self, x: np.ndarray) -> List[np.ndarray]:
        with hp.InferVStreams(self._ng, self._in_params,
                              self._out_params) as pipeline:
            with self._ng.activate(self._ng_params):
                results = pipeline.infer({self._in_info.name: x})
        return [results[info.name] for info in self._out_infos]

    @property
    def output_names(self) -> List[str]:
        return self._output_names

    def __del__(self):
        try:
            self._vdevice.release()
        except Exception:
            pass


def create_backend(args) -> "_ONNXBackend | _HailoBackend":
    """
    Select the inference backend:
      --hef-model provided         →  Hailo-8L (PCIe)
      --model only                 →  ONNX CPU
      --backend=auto  (default)    →  Hailo if .hef given, else CPU
    """
    use_hailo = (args.backend == "hailo" or
                 (args.backend == "auto" and bool(args.hef_model)))

    if use_hailo:
        if not args.hef_model:
            raise ValueError("--hef-model path required with --backend=hailo")
        if not os.path.isfile(args.hef_model):
            raise FileNotFoundError(f"HEF not found: {args.hef_model}")
        return _HailoBackend(args.hef_model)

    if not args.model:
        raise ValueError("Provide --model (ONNX) or --hef-model (Hailo .hef)")
    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"ONNX model not found: {args.model}")
    return _ONNXBackend(args.model)


# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def preprocess_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    x   = rgb.astype(np.float32) / 255.0
    x  -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    x  /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.expand_dims(x.transpose(2, 0, 1), 0).astype(np.float32)


def unpack_outputs(output_names: List[str],
                   raw_outs: List[np.ndarray]):
    out_map = dict(zip(output_names, raw_outs))
    logits  = out_map.get("logits",  raw_outs[0] if len(raw_outs) > 0 else None)
    kcm     = out_map.get("kcm",     raw_outs[1] if len(raw_outs) > 1 else None)
    offsets = out_map.get("offsets", raw_outs[2] if len(raw_outs) > 2 else None)
    if any(v is None for v in (logits, kcm, offsets)):
        raise RuntimeError(
            f"Unexpected model outputs: {[tuple(o.shape) for o in raw_outs]}")
    return logits, kcm, offsets


def decode_box(backend, raw_outs: List[np.ndarray]):
    logits, kcm, offsets = unpack_outputs(backend.output_names, raw_outs)

    # Pure NumPy post-processing (no torch)
    box = POST_PROCESS.forward(offsets.astype(np.float32),
                               kcm.astype(np.float32))

    probs   = softmax_np(logits[0])
    kcm_map = np.maximum(kcm[0, 0], 0)
    if np.max(kcm_map) > 0:
        kcm_map /= np.max(kcm_map)

    return probs, kcm_map, box[0]   # box[0]: (4,) in 224-space


def scale_box_from_224(box_224: np.ndarray,
                       orig_w: int, orig_h: int) -> np.ndarray:
    box = box_224.astype(np.float32).copy()
    box[0::2] = np.clip(box[0::2] / INPUT_W * orig_w, 0, orig_w - 1)
    box[1::2] = np.clip(box[1::2] / INPUT_H * orig_h, 0, orig_h - 1)
    if box[2] < box[0]: box[0], box[2] = box[2], box[0]
    if box[3] < box[1]: box[1], box[3] = box[3], box[1]
    return box


# ═══════════════════════════════════════════════════════════════════════════════
#  LABEL SMOOTHER
# ═══════════════════════════════════════════════════════════════════════════════

class StableLabelSmoother:
    def __init__(self, num_classes: int,
                 window_size: int = 12, min_conf: float = 0.50) -> None:
        self.hist        = deque(maxlen=window_size)
        self.min_conf    = min_conf
        self.current_idx = None

    def update(self, probs: np.ndarray):
        self.hist.append(probs.astype(np.float32))
        avg  = np.mean(np.stack(list(self.hist)), axis=0)
        idx  = int(np.argmax(avg))
        conf = float(avg[idx])
        if self.current_idx is None:
            self.current_idx = idx
        elif idx != self.current_idx and conf >= self.min_conf:
            self.current_idx = idx
        return self.current_idx, conf, avg


# ═══════════════════════════════════════════════════════════════════════════════
#  IMAGE PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def make_overlay(frame_bgr: np.ndarray, kcm_map: np.ndarray,
                 alpha: float = 0.15) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    heat = cv2.resize((kcm_map * 255).astype(np.uint8), (w, h),
                      interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame_bgr, 1.0 - alpha,
                           cv2.applyColorMap(heat, cv2.COLORMAP_JET), alpha, 0)


def crop_from_box(frame_bgr: np.ndarray,
                  box_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy.astype(int)
    x1 = max(0, min(x1, frame_bgr.shape[1] - 1))
    y1 = max(0, min(y1, frame_bgr.shape[0] - 1))
    x2 = max(0, min(x2, frame_bgr.shape[1] - 1))
    y2 = max(0, min(y2, frame_bgr.shape[0] - 1))
    if x2 <= x1 or y2 <= y1:
        return np.full((300, 300, 3), 20, dtype=np.uint8)
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else np.full((300, 300, 3), 20, dtype=np.uint8)


def make_crop_thumbnail(crop_bgr: np.ndarray,
                        thumb_w: int = 320, thumb_h: int = 200) -> np.ndarray:
    canvas = np.full((thumb_h, thumb_w, 3), 20, dtype=np.uint8)
    if crop_bgr is None or crop_bgr.size == 0:
        return canvas
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        return canvas
    scale = min(thumb_w / w, thumb_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas[(thumb_h - nh) // 2:(thumb_h - nh) // 2 + nh,
           (thumb_w - nw) // 2:(thumb_w - nw) // 2 + nw] = resized
    return canvas


def save_result(output_dir: str, raw: np.ndarray,
                overlay: np.ndarray, crop: np.ndarray) -> None:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for tag, img in (("original", raw), ("overlay", overlay), ("crop", crop)):
        p = os.path.join(output_dir, f"{ts}_{tag}.jpg")
        cv2.imwrite(p, img)
        print(f"  saved → {p}")


# ═══════════════════════════════════════════════════════════════════════════════
#  UI DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

def _fill_rect(img, x1, y1, x2, y2, color, alpha):
    sub = img[y1:y2, x1:x2]
    cv2.addWeighted(np.full_like(sub, color), alpha, sub, 1.0 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub


def _put(img, text, x, y, scale, color, thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_corner_box(img: np.ndarray, box_xyxy: np.ndarray,
                    color=C_BOX, arm: int = 22, thickness: int = 2) -> None:
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    for (ox, oy), (hx, hy), (vx, vy) in [
        ((x1, y1), (x1 + arm, y1), (x1, y1 + arm)),
        ((x2, y1), (x2 - arm, y1), (x2, y1 + arm)),
        ((x1, y2), (x1 + arm, y2), (x1, y2 - arm)),
        ((x2, y2), (x2 - arm, y2), (x2, y2 - arm)),
    ]:
        cv2.line(img, (ox, oy), (hx, hy), color, thickness, cv2.LINE_AA)
        cv2.line(img, (ox, oy), (vx, vy), color, thickness, cv2.LINE_AA)


def draw_info(img: np.ndarray, label: str, conf: float,
              latency_ms: float, fps: float,
              box_xyxy: np.ndarray, backend_tag: str) -> None:
    pw, ph = 500, 120
    _fill_rect(img, 10, 10, 10 + pw, 10 + ph, C_BG, PANEL_A)
    cv2.rectangle(img, (10, 10), (14, 10 + ph), C_ACCENT, -1)   # teal strip

    # Row 1 — label + confidence badge
    r1y = 44
    _put(img, label.upper(), 22, r1y, 0.72, C_ACCENT, 2)

    badge = f"{conf * 100:.1f}%"
    (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
    bx = 10 + pw - tw - 20
    by = r1y - 20
    _fill_rect(img, bx - 6, by, bx + tw + 6, by + th + 8, C_ACCENT, 0.25)
    cv2.rectangle(img, (bx - 6, by), (bx + tw + 6, by + th + 8), C_ACCENT, 1)
    _put(img, badge, bx, by + th + 2, 0.52, C_ACCENT)

    # Row 2 — latency / fps / backend tag
    r2y = r1y + 30
    _put(img, "LATENCY", 22, r2y, 0.40, C_MUTED)
    _put(img, f"{latency_ms:.1f} ms", 98, r2y, 0.50, C_ORANGE)
    _put(img, "FPS", 210, r2y, 0.40, C_MUTED)
    _put(img, f"{fps:.1f}", 240, r2y, 0.50, C_ORANGE)
    _put(img, backend_tag, 310, r2y, 0.38, C_MUTED)

    # Row 3 — crop coords
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    _put(img, f"CROP  [{x1}, {y1}, {x2}, {y2}]", 22, r2y + 26, 0.40, C_MUTED)


def draw_footer_controls(img: np.ndarray, show_preview: bool) -> None:
    h, w = img.shape[:2]
    segments = [("[Q/Esc]", "Quit"), ("[C]", "Save"),
                ("[P]", f"Preview {'ON' if show_preview else 'OFF'}")]
    gap = 28
    items = []
    total_w = 0
    for key, desc in segments:
        (kw, _), _ = cv2.getTextSize(key + " " + desc,
                                     cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
        items.append((key, desc, kw))
        total_w += kw + gap

    bw  = total_w + 32
    bx1 = (w - bw) // 2
    bx2 = bx1 + bw
    by1 = h - 46
    by2 = h - 14

    _fill_rect(img, bx1, by1, bx2, by2, C_BG, PANEL_A)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (50, 50, 50), 1)

    cx = bx1 + 16
    ty = by1 + 21
    for i, (key, desc, kw) in enumerate(items):
        (kw_key, _), _ = cv2.getTextSize(key + " ",
                                         cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
        _put(img, key, cx, ty, 0.46, C_ACCENT)
        _put(img, desc, cx + kw_key, ty, 0.46, C_WHITE)
        cx += kw + gap
        if i < len(items) - 1:
            cv2.line(img, (cx - gap // 2, by1 + 8),
                     (cx - gap // 2, by2 - 8), (60, 60, 60), 1, cv2.LINE_AA)


def paste_preview(base_img: np.ndarray, preview_img: np.ndarray,
                  position: str = "bottom_right", margin: int = 20) -> np.ndarray:
    out = base_img.copy()
    bh, bw = out.shape[:2]
    ph, pw = preview_img.shape[:2]
    label_h, pad = 24, 6
    total_w = pw + pad * 2
    total_h = ph + pad * 2 + label_h

    if   position == "top_right":   cx, cy = bw - total_w - margin, margin
    elif position == "bottom_left": cx, cy = margin, bh - total_h - margin
    else:                           cx, cy = bw - total_w - margin, bh - total_h - margin

    if cx < 0 or cy < 0 or cx + total_w > bw or cy + total_h > bh:
        return out

    _fill_rect(out, cx, cy, cx + total_w, cy + total_h, C_BG, 0.72)
    cv2.rectangle(out, (cx, cy), (cx + total_w, cy + total_h), (55, 55, 55), 1)
    cv2.rectangle(out, (cx, cy), (cx + total_w, cy + 2), C_ACCENT, -1)

    _put(out, "CROP PREVIEW", cx + pad + 2, cy + label_h - 6, 0.38, C_MUTED)
    (hw, _), _ = cv2.getTextSize("[P]", cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
    _put(out, "[P]", cx + total_w - hw - pad - 2, cy + label_h - 6, 0.38, C_ACCENT)

    ty = cy + label_h + pad
    out[ty:ty + ph, cx + pad:cx + pad + pw] = preview_img
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="GhostNet CACNet live demo — Pi 5 optimised",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Model / backend
    p.add_argument("--model",     type=str, default="",
                   help="ONNX model path (CPU backend)")
    p.add_argument("--hef-model", type=str, default="",
                   help="Hailo .hef model path (Hailo-8L PCIe backend)")
    p.add_argument("--backend",   type=str, default="auto",
                   choices=["auto", "hailo", "cpu"],
                   help="Force backend selection (auto picks Hailo if .hef given)")

    # Camera  — defaults tuned for Pi 5
    p.add_argument("--camera",     type=int,   default=0)
    p.add_argument("--cam-width",  type=int,   default=640,
                   help="Camera capture width (lower = faster on Pi)")
    p.add_argument("--cam-height", type=int,   default=480)
    p.add_argument("--use-v4l2",   action="store_true",
                   help="Force V4L2 backend (recommended for Pi Camera Module)")

    # Output
    p.add_argument("--output-dir", type=str,   default="demo_live/outputs")
    p.add_argument("--alpha",      type=float, default=0.15,
                   help="KCM heatmap overlay opacity")

    # Window
    p.add_argument("--window-width",  type=int, default=1280)
    p.add_argument("--window-height", type=int, default=720)

    # Smoothing
    p.add_argument("--smooth-window",   type=int,   default=12)
    p.add_argument("--smooth-min-conf", type=float, default=0.50)

    # Crop preview
    p.add_argument("--preview-position", type=str, default="bottom_right",
                   choices=["top_right", "bottom_right", "bottom_left"])
    p.add_argument("--preview-width",         type=int, default=320)
    p.add_argument("--preview-height",        type=int, default=200)
    p.add_argument("--show-preview-on-start", action="store_true")

    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args    = parse_args()
    backend = create_backend(args)
    backend_tag = ("Hailo-8L" if isinstance(backend, _HailoBackend)
                   else "ONNX-CPU")

    # ── Camera ───────────────────────────────────────────────────────────────
    cap_api = cv2.CAP_V4L2 if args.use_v4l2 else cv2.CAP_ANY
    cap     = cv2.VideoCapture(args.camera, cap_api)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
    # MJPEG reduces USB bandwidth on Pi significantly
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    smoother = StableLabelSmoother(
        num_classes=len(CLASS_NAMES),
        window_size=args.smooth_window,
        min_conf=args.smooth_min_conf,
    )

    window_name = "GhostNet · CACNet"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.window_width, args.window_height)

    prev_time         = time.perf_counter()
    fps               = 0.0
    show_crop_preview = args.show_preview_on_start
    preview_size      = (args.preview_width, args.preview_height)

    print(f"Camera  : {args.cam_width}×{args.cam_height}")
    print(f"Backend : {backend_tag}")
    print("Ready   : Q/Esc quit  |  C save  |  P preview")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame read failed.")
                break

            x = preprocess_bgr(frame)

            t0         = time.perf_counter()
            raw_outs   = backend.run(x)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            probs, kcm_map, box_224 = decode_box(backend, raw_outs)
            stable_idx, stable_conf, _ = smoother.update(probs)
            label    = CLASS_NAMES[stable_idx]
            box_orig = scale_box_from_224(box_224, frame.shape[1], frame.shape[0])

            overlay = make_overlay(frame, kcm_map, alpha=args.alpha)
            draw_corner_box(overlay, box_orig)
            crop = crop_from_box(frame, box_orig)

            now = time.perf_counter()
            dt  = now - prev_time
            prev_time = now
            if dt > 0:
                inst = 1.0 / dt
                fps  = inst if fps == 0.0 else (0.9 * fps + 0.1 * inst)

            draw_info(overlay, label, stable_conf, latency_ms, fps,
                      box_orig, backend_tag)
            display = overlay.copy()

            if show_crop_preview:
                thumb   = make_crop_thumbnail(crop, *preview_size)
                display = paste_preview(display, thumb,
                                        position=args.preview_position,
                                        margin=20)

            draw_footer_controls(display, show_crop_preview)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                save_result(args.output_dir, frame, overlay, crop)
            elif key == ord("p"):
                show_crop_preview = not show_crop_preview

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
