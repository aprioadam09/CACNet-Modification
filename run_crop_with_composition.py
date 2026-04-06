import os
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

# Import model dan konfigurasi dari file repositori
from CACNet import CACNet
from config_cropping import cfg

# --- Konfigurasi User ---
INPUT_IMAGE_PATH = 'tests/raw/342407.jpg'   # Path gambar input
OUTPUT_IMAGE_PATH = 'tests/results/342407_n.jpg'        # Path gambar output
MODEL_WEIGHT_PATH = 'pretrained_model/best-FLMS_iou.pth' # Path model
GPU_ID = 0                                  # ID GPU (0 untuk GPU pertama)

# --- Definisi Kelas Komposisi (dari KUPCP_dataset.py) ---
COMPOSITION_CLASSES = [
    'rule of thirds(RoT)', 
    'vertical', 
    'horizontal', 
    'diagonal', 
    'curved',
    'triangle', 
    'center', 
    'symmetric', 
    'pattern'
]

# --- Persiapan Transformasi ---
IMAGE_NET_MEAN = [0.485, 0.456, 0.406]
IMAGE_NET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
])

def load_model(weight_path, device):
    print(f"Memuat model dari {weight_path}...")
    # loadweights=False karena kita memuat state_dict sendiri
    model = CACNet(loadweights=False)
    
    # Load bobot
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval() 
    return model

def preprocess_image(image, device):
    """Resize dan normalisasi gambar sesuai config."""
    im_width, im_height = image.size
    
    if cfg.keep_aspect_ratio:
        scale = float(cfg.image_size[0]) / min(im_height, im_width)
        h = round(im_height * scale / 32.0) * 32
        w = round(im_width * scale / 32.0) * 32
    else:
        h = cfg.image_size[1]
        w = cfg.image_size[0]

    resized_image = image.resize((w, h), Image.ANTIALIAS)
    input_tensor = transform(resized_image).unsqueeze(0) # Tambah batch dimension
    return input_tensor.to(device)

def run_inference():
    # 1. Setup Device
    device = torch.device(f'cuda:{GPU_ID}' if torch.cuda.is_available() else 'cpu')
    print(f"Menggunakan device: {device}")

    # 2. Cek File
    if not os.path.exists(MODEL_WEIGHT_PATH):
        print(f"Error: Model tidak ditemukan di {MODEL_WEIGHT_PATH}")
        return
    if not os.path.exists(INPUT_IMAGE_PATH):
        print(f"Error: Gambar tidak ditemukan di {INPUT_IMAGE_PATH}")
        return

    # 3. Muat Model & Gambar
    model = load_model(MODEL_WEIGHT_PATH, device)
    original_image = Image.open(INPUT_IMAGE_PATH).convert('RGB')
    width, height = original_image.size

    # 4. Preprocess & Inference
    input_tensor = preprocess_image(original_image, device)
    
    with torch.no_grad():
        # Model mengembalikan: 
        # logits (klasifikasi), kcm (heatmap komposisi), crop_box (koordinat)
        logits, kcm, crop_box = model(input_tensor, only_classify=False)

    # --- BAGIAN BARU: Proses Prediksi Komposisi ---
    # Hitung probabilitas dengan Softmax
    probs = F.softmax(logits, dim=1)
    # Ambil kelas dengan probabilitas tertinggi
    max_prob, pred_idx = torch.max(probs, dim=1)
    
    pred_class_name = COMPOSITION_CLASSES[pred_idx.item()]
    confidence_score = max_prob.item() * 100

    print("-" * 30)
    print(f"PREDIKSI KOMPOSISI: {pred_class_name}")
    print(f"Confidence Score  : {confidence_score:.2f}%")
    print("-" * 30)

    # --- Proses Cropping (Sama seperti sebelumnya) ---
    pred_crop = crop_box.detach().cpu()
    
    # Skala balik koordinat ke ukuran asli
    scale_x = width / input_tensor.shape[-1]
    scale_y = height / input_tensor.shape[-2]
    
    pred_crop[:, 0::2] = pred_crop[:, 0::2] * scale_x
    pred_crop[:, 1::2] = pred_crop[:, 1::2] * scale_y

    # Clip koordinat agar tidak keluar batas gambar
    pred_crop[:, 0::2] = torch.clip(pred_crop[:, 0::2], min=0, max=width)
    pred_crop[:, 1::2] = torch.clip(pred_crop[:, 1::2], min=0, max=height)

    best_crop = pred_crop[0].numpy().tolist()
    x1, y1, x2, y2 = [int(x) for x in best_crop]
    
    print(f"Koordinat Crop    : {x1}, {y1}, {x2}, {y2}")

    # Potong dan Simpan
    cropped_img = original_image.crop((x1, y1, x2, y2))
    cropped_img.save(OUTPUT_IMAGE_PATH)
    print(f"Gambar hasil crop disimpan ke: {OUTPUT_IMAGE_PATH}")

if __name__ == '__main__':
    run_inference()