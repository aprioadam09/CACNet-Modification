import os
from pathlib import Path

import cv2
import einops
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt


MODEL_PATH = r"D:\Kuliah\File Pelajaran\Semester 8\CACNet_Modified\CACNet-Pytorch\ptq\quant_sweep_ghostnet\models\E1_ghostnet_best-FCDB_iou_full.onnx"
IMAGE_PATH = r"D:\Kuliah\File Pelajaran\Semester 8\CACNet_Modified\CACNet-Pytorch\tests\raw\test.jpg"
OUTPUT_DIR = r"D:\Kuliah\File Pelajaran\Semester 8\CACNet_Modified\CACNet-Pytorch\tests\visual_outputs"

INPUT_W = 224
INPUT_H = 224


def preprocess_rgb_pil(image: Image.Image):
    resized = image.resize((INPUT_W, INPUT_H), Image.LANCZOS)
    x = np.asarray(resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0).astype(np.float32)
    return x


def softmax_np(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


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


def create_session(model_path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])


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


def save_input_rgb(image: Image.Image, save_path: str):
    image.save(save_path)


def save_kcm_overlay(image: Image.Image, kcm_map: np.ndarray, save_path: str):
    w, h = image.size
    fig = plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.imshow(
        kcm_map,
        cmap="jet",
        alpha=0.45,
        extent=(0, w, h, 0)
    )
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0, dpi=200)
    plt.close(fig)


def save_crop_box_overlay(image: Image.Image, box, save_path: str):
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    x1, y1, x2, y2 = [int(v) for v in box]
    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=6)
    vis.save(save_path)


def save_cropped_output(image: Image.Image, box, save_path: str):
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = image.crop((x1, y1, x2, y2))
    crop.save(save_path)


def save_summary_text(save_path: str, probs: np.ndarray, box):
    class_names = [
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
    idx = int(np.argmax(probs))
    label = class_names[idx]
    conf = float(probs[idx])

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"Predicted class : {label}\n")
        f.write(f"Confidence      : {conf:.4f}\n")
        f.write(f"Crop box        : {box.tolist()}\n")
        f.write("\nAll logits softmax:\n")
        for name, p in zip(class_names, probs):
            f.write(f"- {name}: {float(p):.4f}\n")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = Image.open(IMAGE_PATH).convert("RGB")
    orig_w, orig_h = image.size

    inp = preprocess_rgb_pil(image)

    session = create_session(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    ort_outs = session.run(None, {input_name: inp})

    probs, kcm_map, box_224 = decode_box_from_onnx(session, ort_outs)
    box_orig = scale_box_from_224(box_224, orig_w, orig_h)

    stem = Path(IMAGE_PATH).stem
    out_dir = Path(OUTPUT_DIR) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    save_input_rgb(image, str(out_dir / "1_input_rgb.png"))
    save_kcm_overlay(image, kcm_map, str(out_dir / "2_kcm_overlay.png"))
    save_crop_box_overlay(image, box_orig, str(out_dir / "3_predicted_crop_box.png"))
    save_cropped_output(image, box_orig, str(out_dir / "4_cropped_output.png"))
    save_summary_text(str(out_dir / "summary.txt"), probs, box_orig)

    print("Saved to:", out_dir)
    print("Predicted box:", box_orig)
    print("Predicted class:", int(np.argmax(probs)), float(np.max(probs)))


if __name__ == "__main__":
    main()