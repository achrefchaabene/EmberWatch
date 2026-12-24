import numpy as np
from PIL import Image

def extract_features(path):

    with Image.open(path) as image:

        rgb = np.asarray(
            image.convert("RGB").resize(
                (64, 64), Image.Resampling.LANCZOS
            ),
            dtype=np.float64
        ) / 255.0

    gray = (
        0.299 * rgb[:,:,0]
        + 0.587 * rgb[:,:,1]
        + 0.114 * rgb[:,:,2]
    )

    gy, gx = np.gradient(gray)

    magnitude = np.hypot(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), np.pi)

    features = []

    # Seize cellules spatiales de 16 x 16.
    for y in range(0, 64, 16):

        for x in range(0, 64, 16):

            cell = rgb[y:y+16, x:x+16]
            mag = magnitude[y:y+16, x:x+16]
            angle = orientation[y:y+16, x:x+16]

            features.extend(
                cell.mean(axis=(0,1))
            )

            features.extend(
                cell.std(axis=(0,1))
            )

            hist, _ = np.histogram(
                angle,
                bins=8,
                range=(0, np.pi),
                weights=mag
            )

            hist = hist / (hist.sum() + 1e-8)

            features.extend(hist)

            features.extend([
                mag.mean(),
                mag.std()
            ])

    return np.asarray(features, dtype=np.float64)
