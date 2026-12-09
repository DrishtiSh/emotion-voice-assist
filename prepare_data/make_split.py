"""Make a fixed, mixed validation split from the merged train/ folder.

Keras's validation_split takes the first 20% of each folder in alphabetical order,
which in the merged set is only FER-2013 images. This script instead draws a random
20% from every emotion AND every source dataset (FER-2013, RAF-DB, CK+), so the
validation set has the same mix as the training data.

It copies files (train/ is left untouched) into:
    train_split/<emotion>/   80%, used for training
    val/<emotion>/           20%, used for early stopping and ensemble weights

Run from the repository root, after the merge scripts:  python prepare_data/make_split.py
"""
import os
import random
import shutil
from collections import defaultdict

SRC = "train"
TRAIN_OUT = "train_split"
VAL_OUT = "val"
VAL_FRACTION = 0.2
SEED = 42


def source_of(filename):
    if filename.startswith("Training_"):
        return "FER-2013"
    if filename.startswith("ck_"):
        return "CK+"
    if filename.startswith("train_"):
        return "RAF-DB"
    return "other"


def main():
    if os.path.exists(TRAIN_OUT) or os.path.exists(VAL_OUT):
        raise SystemExit(f"{TRAIN_OUT}/ or {VAL_OUT}/ already exists; remove them to re-split.")

    rng = random.Random(SEED)
    counts = defaultdict(lambda: [0, 0])  # (emotion, source) -> [train, val]

    for emotion in sorted(os.listdir(SRC)):
        folder = os.path.join(SRC, emotion)
        if not os.path.isdir(folder):
            continue
        by_source = defaultdict(list)
        for f in sorted(os.listdir(folder)):
            if not f.startswith("."):
                by_source[source_of(f)].append(f)

        for source, files in by_source.items():
            rng.shuffle(files)
            n_val = round(len(files) * VAL_FRACTION)
            for i, f in enumerate(files):
                out = VAL_OUT if i < n_val else TRAIN_OUT
                os.makedirs(os.path.join(out, emotion), exist_ok=True)
                shutil.copy2(os.path.join(folder, f), os.path.join(out, emotion, f))
                counts[(emotion, source)][1 if out == VAL_OUT else 0] += 1

    print(f"{'emotion':10s} {'source':9s} {'train':>6s} {'val':>6s}")
    for (emotion, source), (t, v) in sorted(counts.items()):
        print(f"{emotion:10s} {source:9s} {t:6d} {v:6d}")
    total_t = sum(t for t, _ in counts.values())
    total_v = sum(v for _, v in counts.values())
    print(f"Total: {total_t} training, {total_v} validation images")


if __name__ == "__main__":
    main()
