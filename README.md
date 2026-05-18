# Image Interpolation from Scratch

A from-scratch Python implementation of three classical image resizing (interpolation) algorithms, built using only **NumPy** and **Pillow** — no OpenCV or skimage.

---

## Algorithms Implemented

| Method | Quality | Speed |
|---|---|---|
| Nearest Neighbor | Low — blocky/pixelated | Fastest |
| Bilinear | Medium — smooth | Moderate |
| Bicubic | High — sharp & smooth | Slowest |

---

## Project Structure

```
image-interpolation/
│
├── interpolation.py     # All three interpolation algorithms + CLI
├── outputs/             # Comparison plots saved here
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/image-interpolation.git
cd image-interpolation
pip install -r requirements.txt
```

---

## Usage

### Basic (uses defaults: 512×384 output)
```bash
python interpolation.py --image path/to/your/image.jpeg
```

### Custom size
```bash
python interpolation.py --image path/to/your/image.jpeg --width 640 --height 480
```

### Save comparison plot
```bash
python interpolation.py --image path/to/your/image.jpeg --save outputs/comparison.png
```

### All options
```
--image   Path to input image (default: sample_image.jpeg)
--width   Target width  (default: 512)
--height  Target height (default: 384)
--save    Path to save output comparison plot (default: outputs/comparison.png)
```

---

## Example Output

Running the script produces a side-by-side comparison:

```
Original | Nearest Neighbor | Bilinear | Bicubic
```

---

## How It Works

### Nearest Neighbor
Maps each output pixel to the closest input pixel using simple floor rounding. Fast but produces a blocky appearance when upscaling.

### Bilinear
Uses center-aligned coordinate mapping and performs weighted interpolation from the 4 surrounding pixels (2×2 neighborhood). Produces smooth results.

### Bicubic
Uses a cubic kernel (Keys kernel, a=−0.5) over a 4×4 neighborhood for each output pixel. Produces the sharpest and most visually appealing results but is the slowest due to pure Python loops.

---

## Notes

- All algorithms are implemented from scratch without image processing libraries
- Bicubic is significantly slower than the others due to the 4×4 neighborhood and pure Python loops — this is expected for an educational implementation
- The bilinear implementation uses vectorized channel computation (no inner loop over channels)

---

## Requirements

- Python 3.8+
- NumPy
- Pillow
- Matplotlib
