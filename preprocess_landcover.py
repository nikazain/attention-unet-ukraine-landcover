import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# Paths
base = "LANDCOVER/landcover.ai.v1/"
img_dir = os.path.join(base, "images")
mask_dir = os.path.join(base, "masks")

output_dir = "landcover-processed"
os.makedirs(output_dir, exist_ok=True)

X, Y = [], []

img_files = sorted(glob.glob(os.path.join(img_dir, "*.tif")))
print("Found", len(img_files), "images")

for img_path in img_files:
    name = os.path.basename(img_path)
    mask_path = os.path.join(mask_dir, name)
    if not os.path.exists(mask_path):
        continue

    img = Image.open(img_path).resize((256, 256))
    mask = Image.open(mask_path).resize((256, 256))

    img = np.array(img).astype("float32") / 255.0
    mask = np.array(mask).astype("int32")

    X.append(img)
    Y.append(mask)

X = np.array(X)
Y = np.array(Y)

print("X shape:", X.shape)
print("Y shape:", Y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

np.save(os.path.join(output_dir, "X_train.npy"), X_train)
np.save(os.path.join(output_dir, "X_test.npy"), X_test)
np.save(os.path.join(output_dir, "y_train.npy"), y_train)
np.save(os.path.join(output_dir, "y_test.npy"), y_test)

print("Saved processed dataset to:", output_dir)
