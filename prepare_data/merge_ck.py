"""Convert the CK+ CSV (FER-2013 format: emotion, pixels, Usage) into 48x48 PNGs
in train/ and test/, skipping the contempt class.

Run from the repository root:  python prepare_data/merge_ck.py
"""
import pandas as pd
import numpy as np
import os
import cv2

# Load CK+ CSV
df = pd.read_csv("ckextended.csv")

# Label mapping (exclude contempt = 7)
label_map = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

train_count = 0
test_count = 0

for _, row in df.iterrows():

    label_num = row["emotion"]

    # Skip contempt
    if label_num == 7:
        continue

    emotion = label_map[label_num]

    # Convert pixel string → image
    pixels = np.array(row["pixels"].split(), dtype="uint8")
    image = pixels.reshape((48, 48))

    usage = row["Usage"]

    if usage == "Training":
        folder = os.path.join("train", emotion)
        train_count += 1
        filename = f"ck_train_{train_count}.png"
    else:
        # PublicTest + PrivateTest → test
        folder = os.path.join("test", emotion)
        test_count += 1
        filename = f"ck_test_{test_count}.png"

    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, filename), image)

print(f"CK TRAIN merged: {train_count}")
print(f"CK TEST merged: {test_count}")
print("CK+ successfully merged.")
