import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import time
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Project 95: Image Super-Resolution using Pretrained Models
# Enhances the resolution of images using ESRGAN (or offline sharpening filter fallback)
# and evaluates upscaling quality using PSNR (Peak Signal-to-Noise Ratio).
# ---------------------------------------------------------------------------
ESRGAN_HUB_URL = "https://tfhub.dev/captain-database/esrgan-tf2/1"

def create_synthetic_ground_truth():
    """Generates a high-contrast 256x256 ground truth image with fine text and grids."""
    img = Image.new("RGB", (256, 256), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Draw geometric details
    for i in range(16, 256, 32):
        draw.line([(i, 0), (i, 256)], fill=(200, 200, 200), width=1)
        draw.line([(0, i), (256, i)], fill=(200, 200, 200), width=1)
        
    # Draw high-contrast shapes
    draw.rectangle([64, 64, 192, 192], outline=(30, 144, 255), width=4)
    draw.ellipse([80, 80, 176, 176], fill=(220, 20, 60))
    
    # Draw a line pattern to check diagonal aliasing
    draw.line([(0, 0), (256, 256)], fill=(0, 0, 0), width=3)
    draw.line([(0, 256), (256, 0)], fill=(0, 0, 0), width=3)
    
    return img

def compute_psnr(img1, img2):
    """Computes the Peak Signal-to-Noise Ratio between two images."""
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    return 20 * np.log10(max_pixel / np.sqrt(mse))

def offline_super_resolution(lr_img):
    """
    Applies high-pass sharpening to bicubic upscaling to simulate super-resolution.
    Acts as a lightweight, 100% offline fallback when TF Hub is unreachable.
    """
    # 1. Upscale to 256x256 using Bicubic
    hr_bicubic = lr_img.resize((256, 256), Image.Resampling.BICUBIC)
    arr = np.array(hr_bicubic).astype(np.float32)
    
    # 2. Sharpening filter to recover edge details
    # Kernel: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
    sharpened = np.zeros_like(arr)
    for c in range(3):
        channel = arr[..., c]
        # Pad edges
        padded = np.pad(channel, 1, mode='edge')
        # Apply convolution
        conv = (
            5 * padded[1:-1, 1:-1]
            - padded[0:-2, 1:-1]
            - padded[2:, 1:-1]
            - padded[1:-1, 0:-2]
            - padded[1:-1, 2:]
        )
        sharpened[..., c] = np.clip(conv, 0, 255)
        
    # Blend original bicubic with sharpened image to balance texture naturalness
    blended = 0.6 * sharpened + 0.4 * arr
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

def main():
    print("=" * 70)
    print("Project 95: Image Super-Resolution using Pretrained Models")
    print("=" * 70)
    
    # 1. Create Ground Truth and Low-Resolution inputs
    gt_img = create_synthetic_ground_truth()
    # Downsample by 4x to 64x64
    lr_img = gt_img.resize((64, 64), Image.Resampling.BOX)
    
    gt_arr = np.array(gt_img)
    lr_arr = np.array(lr_img)
    
    # 2. Baseline Upscalings
    print("[*] Processing baseline interpolations...")
    bilinear_img = lr_img.resize((256, 256), Image.Resampling.BILINEAR)
    bicubic_img = lr_img.resize((256, 256), Image.Resampling.BICUBIC)
    
    bilinear_arr = np.array(bilinear_img)
    bicubic_arr = np.array(bicubic_img)
    
    # 3. Super-Resolution Model Inference
    sr_success = False
    start_time = time.time()
    
    try:
        # Prevent TF Hub from blocking if offline
        import tensorflow_hub as hub
        print(f"[*] Attempting to download/load ESRGAN model from TF Hub...")
        model = hub.load(ESRGAN_HUB_URL)
        print("[+] ESRGAN loaded successfully.")
        
        # Preprocess input (ESRGAN model expects float32 tensor of shape [1, H, W, 3])
        lr_tensor = tf.cast(lr_arr, tf.float32)
        lr_tensor = tf.expand_dims(lr_tensor, 0)
        
        # Run inference
        sr_tensor = model(lr_tensor)
        
        # Deprocess output
        sr_arr = tf.clip_by_value(sr_tensor[0], 0, 255).numpy().astype(np.uint8)
        sr_img = Image.fromarray(sr_arr)
        sr_success = True
        print("[+] ESRGAN inference complete.")
    except Exception as e:
        print(f"[!] ESRGAN loading failed: {e}")
        print("[!] Running Offline Edge-Sharpening Super-Resolution fallback.")
        sr_img = offline_super_resolution(lr_img)
        sr_arr = np.array(sr_img)
        
    elapsed = time.time() - start_time
    print(f"[+] Upscaling process complete in {elapsed:.2f}s")
    
    # 4. Calculate PSNR scores
    psnr_bilinear = compute_psnr(gt_arr, bilinear_arr)
    psnr_bicubic = compute_psnr(gt_arr, bicubic_arr)
    psnr_sr = compute_psnr(gt_arr, sr_arr)
    
    print("\n--- PSNR Upscaling Quality Comparison ---")
    print(f"  Bilinear Interpolation : {psnr_bilinear:.4f} dB")
    print(f"  Bicubic Interpolation  : {psnr_bicubic:.4f} dB")
    print(f"  Super-Resolution (SR)  : {psnr_sr:.4f} dB")
    print("-----------------------------------------")
    
    # 5. Generate Dashboard
    print("[*] Generating visual dashboard...")
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), facecolor='#0F172A')
    
    # Panel 1: Low-Resolution Input (Nearest Neighbor for visualization)
    axes[0, 0].set_facecolor('#1E293B')
    axes[0, 0].imshow(lr_img.resize((256, 256), Image.Resampling.NEAREST))
    axes[0, 0].axis('off')
    axes[0, 0].set_title("1. Low-Res Input (64x64, Zoomed)", color='#94A3B8', fontsize=12, fontweight='bold')
    
    # Panel 2: Bilinear Upscaling
    axes[0, 1].set_facecolor('#1E293B')
    axes[0, 1].imshow(bilinear_img)
    axes[0, 1].axis('off')
    axes[0, 1].set_title(f"2. Bilinear Upscale (PSNR: {psnr_bilinear:.2f} dB)", color='#EF4444', fontsize=12, fontweight='bold')
    
    # Panel 3: Bicubic Upscaling
    axes[1, 0].set_facecolor('#1E293B')
    axes[1, 0].imshow(bicubic_img)
    axes[1, 0].axis('off')
    axes[1, 0].set_title(f"3. Bicubic Upscale (PSNR: {psnr_bicubic:.2f} dB)", color='#F59E0B', fontsize=12, fontweight='bold')
    
    # Panel 4: Super-Resolution Output
    axes[1, 1].set_facecolor('#1E293B')
    axes[1, 1].imshow(sr_img)
    axes[1, 1].axis('off')
    method_title = "ESRGAN" if sr_success else "SR Fallback (Sharpened)"
    axes[1, 1].set_title(f"4. {method_title} (PSNR: {psnr_sr:.2f} dB)", color='#10B981', fontsize=12, fontweight='bold')
    
    fig.suptitle("Project 95: Image Super-Resolution Quality Comparison",
                 fontsize=18, fontweight='bold', color='#E2E8F0', y=0.96)
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    save_path = "super_resolution_results.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
    plt.close()
    
    print(f"[+] Dashboard saved to '{save_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()
