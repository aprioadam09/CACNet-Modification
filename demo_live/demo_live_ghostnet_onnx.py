import argparse
import csv
import json
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import einops
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F


CLASS_NAMES = [
    "rule of thirds",
    "vertical",
    "horizontal",
    "diagonal",
    "curved",
    "triangle",
    "center",
    "symmetric",
    "pattern",
]

INPUT_W = 224
INPUT_H = 224

# UI colors (BGR)
C_BG = (15, 15, 15)
C_ACCENT = (0, 210, 170)
C_WHITE = (230, 230, 230)
C_MUTED = (120, 120, 120)
C_ORANGE = (40, 160, 255)
C_BOX = (0, 210, 170)
C_RED = (60, 80, 220)
PANEL_A = 0.55


def parse_args():
    parser = argparse.ArgumentParser(
        description="GhostNet CACNet live demo with valid ONNX crop decoder"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=r"ptq/quant_sweep_ghostnet/models/E1_ghostnet_best-FCDB_iou_full.onnx",
        help="Path model ONNX",
    )
    parser.add_argument("--camera", type=int, default=0, help="Index webcam")
    parser.add_argument("--output-dir", type=str, default="demo_live/outputs", help="Folder output")
    parser.add_argument("--alpha", type=float, default=0.15, help="Opacity KCM overlay, 0..1")
    parser.add_argument("--cam-width", type=int, default=800, help="Lebar webcam")
    parser.add_argument("--cam-height", type=int, default=600, help="Tinggi webcam")
    parser.add_argument("--window-width", type=int, default=960, help="Lebar window")
    parser.add_argument("--window-height", type=int, default=540, help="Tinggi window")
    parser.add_argument("--smooth-window", type=int, default=12, help="Jumlah frame untuk smoothing label")
    parser.add_argument("--smooth-min-conf", type=float, default=0.50, help="Confidence minimum setelah smoothing")
    parser.add_argument(
        "--preview-position",
        type=str,
        default="bottom_right",
        choices=["top_right", "bottom_right", "bottom_left"],
        help="Posisi crop preview kecil",
    )
    parser.add_argument("--preview-width", type=int, default=220, help="Lebar crop preview")
    parser.add_argument("--preview-height", type=int, default=140, help="Tinggi crop preview")
    parser.add_argument(
        "--show-preview-on-start",
        action="store_true",
        help="Tampilkan crop preview sejak awal",
    )
    parser.add_argument(
        "--show-info-on-start",
        action="store_true",
        help="Tampilkan kontrol lengkap sejak awal",
    )
    parser.add_argument(
        "--save-popup-seconds",
        type=float,
        default=2.0,
        help="Durasi popup save dan preview crop setelah capture",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        help="Jalankan inferensi setiap N frame. 1 = tiap frame",
    )
    return parser.parse_args()


def softmax_np(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def ui_scale_from_image(img):
    h, w = img.shape[:2]
    base = min(w / 1280.0, h / 720.0)
    return float(clamp(base, 0.65, 1.0))


def _fill_rect(img, x1, y1, x2, y2, color, alpha):
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img.shape[1], x2)
    y2 = min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return

    sub = img[y1:y2, x1:x2]
    overlay = np.full_like(sub, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, sub, 1.0 - alpha, 0, sub)
    img[y1:y2, x1:x2] = sub


def _put(img, text, x, y, scale, color, thickness=1):
    cv2.putText(
        img,
        text,
        (int(x), int(y)),
        cv2.FONT_HERSHEY_DUPLEX,
        float(scale),
        color,
        int(thickness),
        cv2.LINE_AA,
    )


def draw_corner_box(img, box_xyxy, color=C_BOX, arm=22, thickness=2):
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    arm = int(arm)
    thickness = int(thickness)

    corners = [
        ((x1, y1), (x1 + arm, y1), (x1, y1 + arm)),
        ((x2, y1), (x2 - arm, y1), (x2, y1 + arm)),
        ((x1, y2), (x1 + arm, y2), (x1, y2 - arm)),
        ((x2, y2), (x2 - arm, y2), (x2, y2 - arm)),
    ]
    for apex, h_end, v_end in corners:
        cv2.line(img, apex, h_end, color, thickness, cv2.LINE_AA)
        cv2.line(img, apex, v_end, color, thickness, cv2.LINE_AA)


def draw_info(img, label, conf, latency_ms, fps, box_xyxy, model_kind, heatmap_on, alpha, benchmark_active):
    s = ui_scale_from_image(img)

    pad_x = int(16 * s)
    pad_y = int(14 * s)
    panel_w = int(520 * s)
    panel_h = int(144 * s)

    _fill_rect(img, 10, 10, 10 + panel_w, 10 + panel_h, C_BG, PANEL_A)
    cv2.rectangle(img, (10, 10), (14, 10 + panel_h), C_ACCENT, -1)

    row1_y = 10 + pad_y + int(22 * s)
    label_upper = label.upper()
    _put(img, label_upper, 10 + pad_x + 6, row1_y, 0.72 * s, C_ACCENT, max(1, int(2 * s)))

    conf_text = f"{conf * 100:.1f}%"
    (tw, th), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_DUPLEX, 0.52 * s, max(1, int(1 * s)))
    badge_x = 10 + panel_w - tw - int(20 * s)
    badge_y = row1_y - int(18 * s)
    _fill_rect(img, badge_x - 6, badge_y, badge_x + tw + 6, badge_y + th + int(8 * s), C_ACCENT, 0.25)
    cv2.rectangle(img, (badge_x - 6, badge_y), (badge_x + tw + 6, badge_y + th + int(8 * s)), C_ACCENT, max(1, int(1 * s)))
    _put(img, conf_text, badge_x, badge_y + th + int(2 * s), 0.52 * s, C_ACCENT, max(1, int(1 * s)))

    row2_y = row1_y + int(30 * s)
    _put(img, "LATENCY", 10 + pad_x + 6, row2_y, 0.42 * s, C_MUTED, 1)
    _put(img, f"{latency_ms:.1f} ms", 10 + pad_x + int(76 * s), row2_y, 0.52 * s, C_ORANGE, 1)

    _put(img, "FPS", 10 + pad_x + int(210 * s), row2_y, 0.42 * s, C_MUTED, 1)
    _put(img, f"{fps:.1f}", 10 + pad_x + int(240 * s), row2_y, 0.52 * s, C_ORANGE, 1)

    _put(img, "MODEL", 10 + pad_x + int(315 * s), row2_y, 0.42 * s, C_MUTED, 1)
    kind_color = C_ACCENT if model_kind == "PTQ" else C_ORANGE
    _put(img, model_kind, 10 + pad_x + int(365 * s), row2_y, 0.52 * s, kind_color, 1)

    row3_y = row2_y + int(24 * s)
    _put(img, "HEATMAP", 10 + pad_x + 6, row3_y, 0.42 * s, C_MUTED, 1)
    heatmap_txt = f"{'ON' if heatmap_on else 'OFF'} ({alpha:.2f})"
    _put(img, heatmap_txt, 10 + pad_x + int(76 * s), row3_y, 0.46 * s, C_WHITE, 1)

    _put(img, "BENCH", 10 + pad_x + int(210 * s), row3_y, 0.42 * s, C_MUTED, 1)
    bench_color = C_RED if benchmark_active else C_WHITE
    _put(img, "REC" if benchmark_active else "IDLE", 10 + pad_x + int(255 * s), row3_y, 0.46 * s, bench_color, 1)

    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    row4_y = row3_y + int(22 * s)
    _put(img, f"CROP  [{x1}, {y1}, {x2}, {y2}]", 10 + pad_x + 6, row4_y, 0.40 * s, C_MUTED, 1)


def draw_minimal_hint(img):
    s = ui_scale_from_image(img)
    h, w = img.shape[:2]
    text = "[I] INFO"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.46 * s, 1)
    pad_x = int(14 * s)
    pad_y = int(10 * s)
    bw = tw + pad_x * 2
    bh = th + pad_y * 2

    x1 = w - bw - int(16 * s)
    y1 = h - bh - int(16 * s)
    x2 = x1 + bw
    y2 = y1 + bh

    _fill_rect(img, x1, y1, x2, y2, C_BG, 0.65)
    cv2.rectangle(img, (x1, y1), (x2, y2), (55, 55, 55), 1)
    _put(img, text, x1 + pad_x, y1 + bh - pad_y, 0.46 * s, C_ACCENT, 1)


def draw_footer_controls(img, show_preview, show_metrics, heatmap_on, benchmark_active):
    s = ui_scale_from_image(img)
    h, w = img.shape[:2]
    preview_state = "ON" if show_preview else "OFF"
    metrics_state = "ON" if show_metrics else "OFF"
    heat_state = "ON" if heatmap_on else "OFF"
    bench_state = "REC" if benchmark_active else "IDLE"

    segments = [
        ("[I]", "Info"),
        ("[Q/Esc]", "Quit"),
        ("[C]", "Save"),
        ("[P]", f"Preview {preview_state}"),
        ("[M]", f"Metrics {metrics_state}"),
        ("[H]", f"Heatmap {heat_state}"),
        ("[[ / ]]", "Alpha"),
        ("[B]", f"Bench {bench_state}"),
    ]

    gap = int(22 * s)
    font_scale = 0.42 * s

    items = []
    total_w = 0
    for key, desc in segments:
        (kw, _), _ = cv2.getTextSize(key + " " + desc, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
        items.append((key, desc, kw))
        total_w += kw + gap

    bar_h = int(34 * s)
    bar_w = total_w + int(28 * s)
    bx1 = max(10, (w - bar_w) // 2)
    bx2 = min(w - 10, bx1 + bar_w)
    by1 = h - bar_h - int(14 * s)
    by2 = by1 + bar_h

    _fill_rect(img, bx1, by1, bx2, by2, C_BG, PANEL_A)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (50, 50, 50), 1)

    cx = bx1 + int(14 * s)
    ty = by1 + int(22 * s)
    for i, (key, desc, kw) in enumerate(items):
        _put(img, key, cx, ty, font_scale, C_ACCENT, 1)
        (kw_only, _), _ = cv2.getTextSize(key + " ", cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
        _put(img, desc, cx + kw_only, ty, font_scale, C_WHITE, 1)
        cx += kw + gap
        if i < len(items) - 1:
            cv2.line(img, (cx - gap // 2, by1 + int(8 * s)), (cx - gap // 2, by2 - int(8 * s)), (60, 60, 60), 1, cv2.LINE_AA)


def paste_preview(base_img, preview_img, position="bottom_right", margin=20, title="CROP PREVIEW", hint="[P]"):
    out = base_img.copy()
    s = ui_scale_from_image(out)

    bh, bw = out.shape[:2]
    ph, pw = preview_img.shape[:2]

    label_h = int(24 * s)
    card_pad = int(6 * s)
    total_w = pw + card_pad * 2
    total_h = ph + card_pad * 2 + label_h
    margin = int(margin * s)

    if position == "top_right":
        cx = bw - total_w - margin
        cy = margin
    elif position == "bottom_left":
        cx = margin
        cy = bh - total_h - margin
    else:
        cx = bw - total_w - margin
        cy = bh - total_h - margin

    if cx < 0 or cy < 0 or cx + total_w > bw or cy + total_h > bh:
        return out

    _fill_rect(out, cx, cy, cx + total_w, cy + total_h, C_BG, 0.72)
    cv2.rectangle(out, (cx, cy), (cx + total_w, cy + total_h), (55, 55, 55), 1)
    cv2.rectangle(out, (cx, cy), (cx + total_w, cy + 2), C_ACCENT, -1)

    _put(out, title, cx + card_pad + 2, cy + label_h - int(6 * s), 0.38 * s, C_MUTED, 1)

    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_DUPLEX, 0.38 * s, 1)
    _put(out, hint, cx + total_w - hw - card_pad - 2, cy + label_h - int(6 * s), 0.38 * s, C_ACCENT, 1)

    ty = cy + label_h + card_pad
    tx = cx + card_pad
    out[ty:ty + ph, tx:tx + pw] = preview_img
    return out


def draw_save_popup(img, seconds_left):
    s = ui_scale_from_image(img)
    h, w = img.shape[:2]

    text1 = "PHOTO SAVED"
    text2 = f"Preview shown for {seconds_left:.1f}s"

    (tw1, th1), _ = cv2.getTextSize(text1, cv2.FONT_HERSHEY_DUPLEX, 0.72 * s, max(1, int(2 * s)))
    (tw2, th2), _ = cv2.getTextSize(text2, cv2.FONT_HERSHEY_DUPLEX, 0.44 * s, 1)

    bw = max(tw1, tw2) + int(28 * s)
    bh = th1 + th2 + int(30 * s)

    x1 = (w - bw) // 2
    y1 = int(24 * s)
    x2 = x1 + bw
    y2 = y1 + bh

    _fill_rect(img, x1, y1, x2, y2, C_BG, 0.78)
    cv2.rectangle(img, (x1, y1), (x2, y2), C_ACCENT, 1)
    cv2.rectangle(img, (x1, y1), (x1 + int(4 * s), y2), C_ACCENT, -1)

    _put(img, text1, x1 + int(18 * s), y1 + int(28 * s), 0.72 * s, C_ACCENT, max(1, int(2 * s)))
    _put(img, text2, x1 + int(18 * s), y1 + int(28 * s) + th1 + int(10 * s), 0.44 * s, C_WHITE, 1)


def preprocess_bgr(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0).astype(np.float32)
    return x


def generate_anchors(anchor_stride: int) -> torch.Tensor:
    assert anchor_stride <= 16
    p_h = np.array([2 + i * 4 for i in range(16 // anchor_stride)])
    p_w = np.array([2 + i * 4 for i in range(16 // anchor_stride)])
    num_anchors = len(p_h) * len(p_h)
    anchors = torch.zeros((num_anchors, 2), dtype=torch.float32)
    k = 0
    for i in range(len(p_w)):
        for j in range(len(p_h)):
            anchors[k, 1] = p_w[j]
            anchors[k, 0] = p_h[i]
            k += 1
    return anchors


def shift(shape, stride, anchors):
    shift_w = torch.arange(0, shape[0], dtype=torch.float32) * stride
    shift_h = torch.arange(0, shape[1], dtype=torch.float32) * stride
    shift_w, shift_h = torch.meshgrid(shift_w, shift_h, indexing="ij")
    shifts = torch.stack([shift_w, shift_h], dim=-1)
    trans_anchors = einops.rearrange(anchors, "a c -> a 1 1 c")
    trans_shifts = einops.rearrange(shifts, "h w c -> 1 h w c")
    return trans_anchors + trans_shifts


class OnnxPostProcess(torch.nn.Module):
    def __init__(self, anchor_stride=8, image_size=(224, 224)):
        super().__init__()
        self.num_anchors = (16 // anchor_stride) ** 2
        anchors = generate_anchors(anchor_stride)
        feat_shape = (image_size[0] // 16, image_size[1] // 16)
        all_anchors = shift(feat_shape, 16, anchors)
        all_anchors = all_anchors.float().unsqueeze(0)
        self.upscale_factor = self.num_anchors // 2

        anchors_x = F.pixel_shuffle(all_anchors[..., 0], upscale_factor=self.upscale_factor)
        anchors_y = F.pixel_shuffle(all_anchors[..., 1], upscale_factor=self.upscale_factor)
        all_anchors = torch.stack([anchors_x, anchors_y], dim=-1).squeeze(1)
        self.register_buffer("all_anchors", all_anchors)

        grid_x = (all_anchors[..., 0] - image_size[0] / 2) / (image_size[0] / 2)
        grid_y = (all_anchors[..., 1] - image_size[1] / 2) / (image_size[1] / 2)
        grid = torch.stack([grid_x, grid_y], dim=-1)
        self.register_buffer("grid", grid)

    def forward(self, offsets, kcm):
        offsets = einops.rearrange(offsets, "b (n c) h w -> b n h w c", n=self.num_anchors, c=4)
        coords = [F.pixel_shuffle(offsets[..., i], upscale_factor=self.upscale_factor) for i in range(4)]
        offsets = torch.stack(coords, dim=-1).squeeze(1)

        regression = torch.zeros_like(offsets)
        regression[..., 0::2] = offsets[..., 0::2] + self.all_anchors[..., 0:1]
        regression[..., 1::2] = offsets[..., 1::2] + self.all_anchors[..., 1:2]

        trans_grid = einops.repeat(self.grid, "1 h w c -> b h w c", b=offsets.shape[0])
        sample_kcm = F.grid_sample(kcm, trans_grid, mode="bilinear", align_corners=True)
        reg_weight = F.softmax(sample_kcm.flatten(1), dim=1).unsqueeze(-1)

        regression = einops.rearrange(regression, "b h w c -> b (h w) c")
        weighted_reg = torch.sum(reg_weight * regression, dim=1)
        return weighted_reg


POST_PROCESS = OnnxPostProcess(anchor_stride=8, image_size=(INPUT_H, INPUT_W)).eval()


class StableLabelSmoother:
    def __init__(self, num_classes, window_size=12, min_conf=0.50):
        self.num_classes = num_classes
        self.window_size = window_size
        self.min_conf = min_conf
        self.hist = deque(maxlen=window_size)
        self.current_idx = None

    def update(self, probs):
        self.hist.append(probs.astype(np.float32))
        avg_probs = np.mean(np.stack(self.hist, axis=0), axis=0)
        idx = int(np.argmax(avg_probs))
        conf = float(avg_probs[idx])
        if self.current_idx is None:
            self.current_idx = idx
        elif idx != self.current_idx and conf >= self.min_conf:
            self.current_idx = idx
        return self.current_idx, conf, avg_probs


def create_session(model_path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def unpack_outputs(session, ort_outs):
    output_names = [o.name for o in session.get_outputs()]
    out_map = {name: arr for name, arr in zip(output_names, ort_outs)}
    logits = out_map.get("logits", ort_outs[0] if len(ort_outs) > 0 else None)
    kcm = out_map.get("kcm", ort_outs[1] if len(ort_outs) > 1 else None)
    offsets = out_map.get("offsets", ort_outs[2] if len(ort_outs) > 2 else None)
    if logits is None or kcm is None or offsets is None:
        found_shapes = [tuple(o.shape) for o in ort_outs]
        raise RuntimeError(f"Output ONNX tidak cocok. Ditemukan shapes: {found_shapes}")
    return logits, kcm, offsets


def decode_box_from_onnx(session, ort_outs):
    logits, kcm, offsets = unpack_outputs(session, ort_outs)
    kcm_t = torch.from_numpy(kcm).float()
    offsets_t = torch.from_numpy(offsets).float()
    box_t = POST_PROCESS(offsets_t, kcm_t)
    probs = softmax_np(logits[0])
    kcm_map = kcm[0, 0]
    kcm_map = np.maximum(kcm_map, 0)
    if np.max(kcm_map) > 0:
        kcm_map = kcm_map / np.max(kcm_map)
    return probs, kcm_map, box_t[0].detach().cpu().numpy()


def scale_box_from_224(box_224, orig_w, orig_h):
    box = np.array(box_224, dtype=np.float32).copy()
    box[0::2] = np.clip(box[0::2] / INPUT_W * orig_w, 0, orig_w - 1)
    box[1::2] = np.clip(box[1::2] / INPUT_H * orig_h, 0, orig_h - 1)
    if box[2] < box[0]:
        box[0], box[2] = box[2], box[0]
    if box[3] < box[1]:
        box[1], box[3] = box[3], box[1]
    return box


def make_overlay(frame_bgr, kcm_map, alpha=0.15):
    h, w = frame_bgr.shape[:2]
    heat = (kcm_map * 255.0).astype(np.uint8)
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(frame_bgr, 1.0 - alpha, heat_color, alpha, 0)


def crop_from_box(frame_bgr, box_xyxy):
    x1, y1, x2, y2 = box_xyxy.astype(int)
    x1 = max(0, min(x1, frame_bgr.shape[1] - 1))
    y1 = max(0, min(y1, frame_bgr.shape[0] - 1))
    x2 = max(0, min(x2, frame_bgr.shape[1] - 1))
    y2 = max(0, min(y2, frame_bgr.shape[0] - 1))
    if x2 <= x1 or y2 <= y1:
        return np.full((300, 300, 3), 20, dtype=np.uint8)
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else np.full((300, 300, 3), 20, dtype=np.uint8)


def make_crop_thumbnail(crop_bgr, thumb_w=220, thumb_h=140):
    canvas = np.full((thumb_h, thumb_w, 3), 20, dtype=np.uint8)
    if crop_bgr is None or crop_bgr.size == 0:
        return canvas
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        return canvas
    scale = min(thumb_w / w, thumb_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x0 = (thumb_w - new_w) // 2
    y0 = (thumb_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def detect_model_kind(model_path: str) -> str:
    name = Path(model_path).name.lower()
    if name.startswith(("e1_", "e2_", "e3_", "e4_", "s1_", "s2_", "s3_")):
        return "PTQ"
    model_path_lower = str(model_path).lower()
    if "quant_sweep_ghostnet" in model_path_lower:
        return "PTQ"
    return "FLOAT"


def save_result(output_dir, raw_frame, overlay_frame, crop_frame):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = {
        "original": os.path.join(output_dir, f"{ts}_original.jpg"),
        "overlay": os.path.join(output_dir, f"{ts}_overlay.jpg"),
        "crop": os.path.join(output_dir, f"{ts}_crop.jpg"),
    }
    cv2.imwrite(paths["original"], raw_frame)
    cv2.imwrite(paths["overlay"], overlay_frame)
    cv2.imwrite(paths["crop"], crop_frame)
    return paths


def save_benchmark_csv(output_dir, rows, prefix="benchmark"):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"{prefix}_{ts}.csv")

    fieldnames = [
        "frame_idx",
        "timestamp",
        "latency_ms",
        "fps",
        "label",
        "confidence",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "heatmap_on",
        "heatmap_alpha",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def save_benchmark_summary(output_dir, rows, args, model_kind, prefix="benchmark_summary"):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(output_dir, f"{prefix}_{ts}.json")

    if len(rows) == 0:
        summary = {
            "num_frames": 0,
            "avg_latency_ms": None,
            "min_latency_ms": None,
            "max_latency_ms": None,
            "avg_fps": None,
            "min_fps": None,
            "max_fps": None,
            "model_path": args.model,
            "model_type": model_kind,
            "camera_resolution": f"{args.cam_width}x{args.cam_height}",
        }
    else:
        latencies = [r["latency_ms"] for r in rows]
        fps_vals = [r["fps"] for r in rows]

        summary = {
            "num_frames": len(rows),
            "avg_latency_ms": float(np.mean(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
            "avg_fps": float(np.mean(fps_vals)),
            "min_fps": float(np.min(fps_vals)),
            "max_fps": float(np.max(fps_vals)),
            "model_path": args.model,
            "model_type": model_kind,
            "camera_resolution": f"{args.cam_width}x{args.cam_height}",
            "infer_every": args.infer_every,
        }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    return json_path


def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model tidak ditemukan: {args.model}")

    model_kind = detect_model_kind(args.model)

    print(f"[MODEL PATH] {args.model}")
    print(f"[MODEL TYPE] {model_kind}")
    print(f"[ALPHA] {args.alpha}")
    print(f"[CAMERA] {args.cam_width}x{args.cam_height}")
    print(f"[INFER EVERY] {args.infer_every}")

    sess = create_session(args.model)
    input_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka webcam index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)

    smoother = StableLabelSmoother(
        num_classes=len(CLASS_NAMES),
        window_size=args.smooth_window,
        min_conf=args.smooth_min_conf,
    )

    window_name = f"GhostNet CACNet Live [{model_kind}]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.window_width, args.window_height)

    prev_time = time.perf_counter()
    fps = 0.0

    show_crop_preview = args.show_preview_on_start
    preview_position = args.preview_position
    preview_size = (args.preview_width, args.preview_height)

    show_controls = args.show_info_on_start
    show_metrics = False
    heatmap_on = True
    heatmap_alpha = float(args.alpha)

    benchmark_active = False
    benchmark_rows = []
    frame_idx = 0

    save_popup_until = 0.0
    save_popup_crop = None
    save_popup_paths = None

    last_pred = {
        "label": CLASS_NAMES[0],
        "conf": 0.0,
        "box_orig": np.array([0, 0, 10, 10], dtype=np.float32),
        "kcm_map": np.zeros((INPUT_H, INPUT_W), dtype=np.float32),
        "latency_ms": 0.0,
    }

    print("Ready")
    print("[I] Info | [Q/Esc] Quit | [C] Save | [P] Preview | [M] Metrics | [H] Heatmap | [[ / ]] Alpha | [B] Benchmark")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Gagal membaca frame.")
                break

            do_infer = (frame_idx % max(1, args.infer_every) == 0)

            if do_infer:
                x = preprocess_bgr(frame)
                t0 = time.perf_counter()
                ort_outs = sess.run(None, {input_name: x})
                latency_ms = (time.perf_counter() - t0) * 1000.0

                probs, kcm_map, box_224 = decode_box_from_onnx(sess, ort_outs)
                stable_idx, stable_conf, _ = smoother.update(probs)
                label = CLASS_NAMES[stable_idx]
                box_orig = scale_box_from_224(box_224, frame.shape[1], frame.shape[0])

                last_pred = {
                    "label": label,
                    "conf": stable_conf,
                    "box_orig": box_orig,
                    "kcm_map": kcm_map,
                    "latency_ms": latency_ms,
                }
            else:
                label = last_pred["label"]
                stable_conf = last_pred["conf"]
                box_orig = last_pred["box_orig"]
                kcm_map = last_pred["kcm_map"]
                latency_ms = last_pred["latency_ms"]

            if heatmap_on:
                overlay = make_overlay(frame, kcm_map, alpha=heatmap_alpha)
            else:
                overlay = frame.copy()

            draw_corner_box(
                overlay,
                box_orig,
                color=C_BOX,
                arm=int(22 * ui_scale_from_image(overlay)),
                thickness=max(1, int(2 * ui_scale_from_image(overlay))),
            )

            crop = crop_from_box(frame, box_orig)

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            if benchmark_active:
                x1, y1, x2, y2 = [int(v) for v in box_orig]
                benchmark_rows.append({
                    "frame_idx": frame_idx,
                    "timestamp": time.time(),
                    "latency_ms": float(latency_ms),
                    "fps": float(fps),
                    "label": label,
                    "confidence": float(stable_conf),
                    "box_x1": x1,
                    "box_y1": y1,
                    "box_x2": x2,
                    "box_y2": y2,
                    "heatmap_on": bool(heatmap_on),
                    "heatmap_alpha": float(heatmap_alpha),
                })

            display_img = overlay.copy()

            if show_metrics:
                draw_info(
                    display_img,
                    label,
                    stable_conf,
                    latency_ms,
                    fps,
                    box_orig,
                    model_kind,
                    heatmap_on,
                    heatmap_alpha,
                    benchmark_active,
                )

            if show_crop_preview:
                thumb = make_crop_thumbnail(
                    crop,
                    thumb_w=preview_size[0],
                    thumb_h=preview_size[1],
                )
                display_img = paste_preview(
                    display_img,
                    thumb,
                    position=preview_position,
                    margin=20,
                    title="CROP PREVIEW",
                    hint="[P]",
                )

            if now < save_popup_until and save_popup_crop is not None:
                popup_thumb = make_crop_thumbnail(
                    save_popup_crop,
                    thumb_w=int(preview_size[0] * 1.05),
                    thumb_h=int(preview_size[1] * 1.05),
                )
                display_img = paste_preview(
                    display_img,
                    popup_thumb,
                    position="top_right",
                    margin=18,
                    title="LAST CAPTURE",
                    hint="[C]",
                )
                draw_save_popup(display_img, save_popup_until - now)

            if show_controls:
                draw_footer_controls(
                    display_img,
                    show_crop_preview,
                    show_metrics,
                    heatmap_on,
                    benchmark_active,
                )
            else:
                draw_minimal_hint(display_img)

            cv2.imshow(window_name, display_img)

            frame_idx += 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("i"):
                show_controls = not show_controls
            elif key == ord("c"):
                paths = save_result(args.output_dir, frame, overlay, crop)
                save_popup_until = time.perf_counter() + args.save_popup_seconds
                save_popup_crop = crop.copy() if crop is not None else None
                save_popup_paths = paths
                print(f"[SAVE] {paths['original']}")
                print(f"[SAVE] {paths['overlay']}")
                print(f"[SAVE] {paths['crop']}")
            elif key == ord("p"):
                show_crop_preview = not show_crop_preview
            elif key == ord("m"):
                show_metrics = not show_metrics
            elif key == ord("h"):
                heatmap_on = not heatmap_on
            elif key == ord("["):
                heatmap_alpha = max(0.0, round(heatmap_alpha - 0.05, 2))
                print(f"[HEATMAP ALPHA] {heatmap_alpha:.2f}")
            elif key == ord("]"):
                heatmap_alpha = min(1.0, round(heatmap_alpha + 0.05, 2))
                print(f"[HEATMAP ALPHA] {heatmap_alpha:.2f}")
            elif key == ord("b"):
                if not benchmark_active:
                    benchmark_active = True
                    benchmark_rows = []
                    print("[BENCHMARK] Started")
                else:
                    benchmark_active = False
                    csv_path = save_benchmark_csv(args.output_dir, benchmark_rows)
                    json_path = save_benchmark_summary(args.output_dir, benchmark_rows, args, model_kind)
                    print(f"[BENCHMARK] Saved CSV: {csv_path}")
                    print(f"[BENCHMARK] Saved Summary: {json_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()