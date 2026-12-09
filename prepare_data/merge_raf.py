"""Copy the RAF-DB basic-expression images from raf-db/DATASET/{train,test}/1..7
into train/ and test/ with emotion-named folders.

Run from the repository root:  python prepare_data/merge_raf.py
"""
import os
import shutil

# Label mapping
label_map = {
    "1": "surprise",
    "2": "fear",
    "3": "disgust",
    "4": "happy",
    "5": "sad",
    "6": "angry",
    "7": "neutral"
}

raf_base = "raf-db/DATASET"

def merge_split(split):
    src_split_path = os.path.join(raf_base, split)

    total = 0

    for label_num, emotion in label_map.items():
        src_folder = os.path.join(src_split_path, label_num)
        dst_folder = os.path.join(split, emotion)

        os.makedirs(dst_folder, exist_ok=True)

        if not os.path.exists(src_folder):
            continue

        for file in os.listdir(src_folder):
            src_file = os.path.join(src_folder, file)
            dst_file = os.path.join(dst_folder, file)

            shutil.copy(src_file, dst_file)
            total += 1

    print(f"{split.upper()} merged: {total} images")

merge_split("train")
merge_split("test")

print("RAF merged successfully.")
