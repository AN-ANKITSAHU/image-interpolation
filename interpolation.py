from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def load_image(image_path):
    """Load an image from the given path and return it as a numpy array."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")

    original_image = Image.open(image_path)
    image_array = np.array(original_image)

    print(f"Original image format: {original_image.format}")
    print(f"Original image size:   {original_image.size}")
    print(f"Original image shape:  {image_array.shape}")

    return image_array


def nearest_neighbor_interpolation(image_array, target_size):
    """
    Resize image using Nearest Neighbor Interpolation.

    Args:
        image_array (np.ndarray): Input image of shape (H, W, C).
        target_size (tuple): (new_width, new_height).

    Returns:
        np.ndarray: Resized image.
    """
    h, w, c = image_array.shape
    new_w, new_h = target_size

    resized = np.zeros((new_h, new_w, c), dtype=image_array.dtype)

    h_scale = h / new_h
    w_scale = w / new_w

    for i in range(new_h):
        for j in range(new_w):
            x = min(int(i * h_scale), h - 1)
            y = min(int(j * w_scale), w - 1)
            resized[i, j] = image_array[x, y]

    return resized


def bilinear_interpolation(image_array, target_size):
    """
    Resize image using Bilinear Interpolation.

    Args:
        image_array (np.ndarray): Input image of shape (H, W, C).
        target_size (tuple): (new_width, new_height).

    Returns:
        np.ndarray: Resized image.
    """
    h, w, c = image_array.shape
    new_w, new_h = target_size

    resized = np.zeros((new_h, new_w, c), dtype=np.float32)

    h_scale = h / new_h
    w_scale = w / new_w

    for i in range(new_h):
        for j in range(new_w):
            # Center-aligned mapping
            x = (i + 0.5) * h_scale - 0.5
            y = (j + 0.5) * w_scale - 0.5

            x0 = max(0, int(np.floor(x)))
            x1 = min(x0 + 1, h - 1)
            y0 = max(0, int(np.floor(y)))
            y1 = min(y0 + 1, w - 1)

            dx = x - x0
            dy = y - y0

            # Vectorized over channels (no inner loop needed)
            resized[i, j] = (
                (1 - dx) * (1 - dy) * image_array[x0, y0] +
                dx       * (1 - dy) * image_array[x1, y0] +
                (1 - dx) * dy       * image_array[x0, y1] +
                dx       * dy       * image_array[x1, y1]
            )

    return resized.astype(image_array.dtype)


def cubic_weight(t, a=-0.5):
    """Compute the bicubic kernel weight for distance t."""
    t = abs(t)
    if t <= 1:
        return (a + 2) * t**3 - (a + 3) * t**2 + 1
    elif t < 2:
        return a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
    else:
        return 0


def bicubic_interpolation(image_array, target_size):
    """
    Resize image using Bicubic Interpolation.

    Args:
        image_array (np.ndarray): Input image of shape (H, W, C).
        target_size (tuple): (new_width, new_height).

    Returns:
        np.ndarray: Resized image.
    """
    h, w, c = image_array.shape
    new_w, new_h = target_size

    resized = np.zeros((new_h, new_w, c), dtype=np.float32)

    h_scale = h / new_h
    w_scale = w / new_w

    for i in range(new_h):
        for j in range(new_w):
            x = (i + 0.5) * h_scale - 0.5
            y = (j + 0.5) * w_scale - 0.5

            x_int = int(np.floor(x))
            y_int = int(np.floor(y))

            for k in range(c):
                pixel = 0.0
                weight_sum = 0.0

                for m in range(-1, 3):
                    for n in range(-1, 3):
                        xm = min(max(x_int + m, 0), h - 1)
                        yn = min(max(y_int + n, 0), w - 1)

                        wx = cubic_weight(x - (x_int + m))
                        wy = cubic_weight(y - (y_int + n))

                        wxy = wx * wy
                        pixel += image_array[xm, yn, k] * wxy
                        weight_sum += wxy

                resized[i, j, k] = pixel / weight_sum if weight_sum != 0 else 0

    return np.clip(resized, 0, 255).astype(image_array.dtype)


def plot_results(original, nearest, bilinear, bicubic, save_path=None):
    """Plot and optionally save the comparison of all interpolation methods."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    images = [original, nearest, bilinear, bicubic]
    titles = ["Original", "Nearest Neighbor", "Bilinear", "Bicubic"]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved comparison plot to: {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Image Interpolation: Nearest Neighbor, Bilinear, Bicubic")
    parser.add_argument("--image",  type=str, default="sample_image.jpeg", help="Path to input image")
    parser.add_argument("--width",  type=int, default=512,  help="Target width")
    parser.add_argument("--height", type=int, default=384,  help="Target height")
    parser.add_argument("--save",   type=str, default="outputs/comparison.png", help="Path to save comparison plot")
    args = parser.parse_args()

    target_size = (args.width, args.height)
    print(f"Target resizing size: {target_size}\n")

    # Load image
    image_array = load_image(args.image)

    # Run each interpolation once and reuse results
    print("\nRunning Nearest Neighbor Interpolation...")
    nearest_img = nearest_neighbor_interpolation(image_array, target_size)
    print(f"  Output shape: {nearest_img.shape}")

    print("Running Bilinear Interpolation...")
    bilinear_img = bilinear_interpolation(image_array, target_size)
    print(f"  Output shape: {bilinear_img.shape}")

    print("Running Bicubic Interpolation (slowest — pure Python)...")
    bicubic_img = bicubic_interpolation(image_array, target_size)
    print(f"  Output shape: {bicubic_img.shape}")

    # Plot comparison
    plot_results(image_array, nearest_img, bilinear_img, bicubic_img, save_path=args.save)


if __name__ == "__main__":
    main()
