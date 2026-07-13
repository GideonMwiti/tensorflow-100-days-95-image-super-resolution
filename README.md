# Project 95: Image Super-Resolution using Pretrained Models

This repository implements an **Image Super-Resolution and Performance Evaluation** pipeline. The system compares standard bilinear and bicubic interpolation models against a pre-trained **ESRGAN (Enhanced Super-Resolution Generative Adversarial Networks)** model, evaluating upscaling quality using Peak Signal-to-Noise Ratio (PSNR).

---

## Technical and Mathematical Overview

### 1. Image Upscaling Interpolation
Traditional image upscaling computes missing pixel intensities using local color values:
- **Bilinear Interpolation:** Performs linear interpolation in both vertical and horizontal directions, using the 4 nearest pixel values.
- **Bicubic Interpolation:** Uses a cubic convolution algorithm considering the 16 nearest pixel values to produce smoother surfaces.

### 2. ESRGAN (Enhanced SRGAN)
ESRGAN improves upon the classic SRGAN architecture by:
- Replacing Residual Blocks with **Residual-in-Residual Dense Blocks (RRDB)**, which remove batch normalization layers and utilize dense connections to increase capacity.
- Employing a **Relativistic Discriminator** that estimates the probability that the real image is relatively more realistic than the generated image.
- Using a features-based **Perceptual Loss** extracted from VGG layers prior to activation rather than post-activation to capture texture detail.

### 3. PSNR (Peak Signal-to-Noise Ratio)
The visual reconstruction quality of the upscaled images is compared to the ground-truth image using the Mean Squared Error (MSE) and PSNR:

$$\text{MSE} = \frac{1}{M \cdot N} \sum_{i=1}^{M} \sum_{j=1}^{N} \left[ I_{\text{GT}}(i,j) - I_{\text{pred}}(i,j) \right]^2$$

$$\text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right)$$

where $\text{MAX}_I$ is the maximum possible pixel value ($255.0$). Higher PSNR values indicate closer alignment with the high-resolution source.

---

## Offline Edge-Sharpening Fallback

To support environments with limited internet connections or restricted TensorFlow Hub access, the script falls back to an **edge-sharpening convolution filter**. It applies a high-pass sharpening kernel to the bicubic upscaled frame to recover high-frequency detail textures:

$$K = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$$

$$I_{\text{sharpened}} = I_{\text{bicubic}} * K$$

The final representation blends the original smooth bicubic image with the sharpened image to balance texture naturalness.

---

## Getting Started

### Prerequisites
Install the required dependencies:

```bash
pip install tensorflow tensorflow-hub numpy pillow matplotlib
```

### Running the Project
Run the super-resolution comparison:

```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `super_resolution_results.png`.

The dashboard presents four panels:
1. **Low-Res Input (64x64 Zoomed):** Visualizes the aliased, low-resolution target.
2. **Bilinear Upscale:** Result of 4x bilinear interpolation.
3. **Bicubic Upscale:** Result of 4x bicubic interpolation.
4. **Super-Resolution Output:** Demonstrates high-frequency details recovered by ESRGAN (or the sharpening filter fallback) along with their corresponding PSNR scores.
