import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# --- Paths ---
base = "LANDCOVER/landcover.ai.v1"
img_dir = os.path.join(base, "images")
mask_dir = os.path.join(base, "masks")

output_dir = "landcover-patches-processed"
os.makedirs(output_dir, exist_ok=True)

PATCH_SIZE = 256
STRIDE = 256  # you can change to 128 for more overlapping patches

X_patches = []
Y_patches = []

image_paths = sorted(glob.glob(os.path.join(img_dir, "*.tif")))

print(f"Found {len(image_paths)} large images")

for img_path in image_paths:
    img_name = os.path.splitext(os.path.basename(img_path))[0]

    # Try both .tif and .png for masks, depending on how LandCoverAI is stored
    candidate_masks = [
        os.path.join(mask_dir, img_name + ".tif"),
        os.path.join(mask_dir, img_name + ".png"),
    ]
    mask_path = None
    for c in candidate_masks:
        if os.path.exists(c):
            mask_path = c
            break

    if mask_path is None:
        print(f"[WARN] No mask found for {img_name}, skipping")
        continue

    # Load image + mask
    img = np.array(Image.open(img_path))
    mask = np.array(Image.open(mask_path))

    # Ensure image is H x W x 3
    if img.ndim == 2:  # grayscale
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] > 3:
        img = img[..., :3]

    h, w = mask.shape[:2]
    print(f"Processing {img_name} with size {h}x{w}")

    # Slide a 256x256 window
    for y in range(0, h - PATCH_SIZE + 1, STRIDE):
        for x in range(0, w - PATCH_SIZE + 1, STRIDE):
            img_patch = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            mask_patch = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            # Skip empty background patches
            if np.all(mask_patch == 0):
                continue

            X_patches.append(img_patch)
            Y_patches.append(mask_patch)

X = np.array(X_patches, dtype=np.uint8)
Y = np.array(Y_patches, dtype=np.uint8)

print("Total patches before sampling:", X.shape[0])

# If there are too many, randomly downsample to e.g. 5000 patches
MAX_PATCHES = 5000
if X.shape[0] > MAX_PATCHES:
    rng = np.random.RandomState(42)
    idx = rng.choice(X.shape[0], size=MAX_PATCHES, replace=False)
    X = X[idx]
    Y = Y[idx]
    print(f"Downsampled to {MAX_PATCHES} patches")

print("Final X shape:", X.shape)
print("Final Y shape:", Y.shape)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

np.save(os.path.join(output_dir, "X_train.npy"), X_train)
np.save(os.path.join(output_dir, "X_test.npy"), X_test)
np.save(os.path.join(output_dir, "y_train.npy"), y_train)
np.save(os.path.join(output_dir, "y_test.npy"), y_test)

print("Saved processed dataset to:", output_dir)
