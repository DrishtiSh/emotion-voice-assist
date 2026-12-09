"""Train an EfficientNet-B0 (224x224 RGB, ImageNet weights) and save
models/effnet_seed{SEED}_lr{LR}.keras.

Run from the repository root:  python train_efficientnet.py SEED LR
The ensemble uses:  python train_efficientnet.py 100 0.0005
               and  python train_efficientnet.py 42 0.001
Uses train_split/ for training and val/ for validation (made by
prepare_data/make_split.py).
"""
import tensorflow as tf
import numpy as np
import random
import sys
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================
# CONFIG FROM TERMINAL
# =========================
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3

print(f"Running with SEED={SEED}, LR={LR}")

# Set seeds
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_STAGE1 = 8
EPOCHS_STAGE2 = 12   # slightly increased

train_dir = "train_split"
val_dir = "val"
test_dir = "test"

# =========================
# DATA GENERATORS (FIXED)
# =========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # ✅ FIX
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2]
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input   # ✅ FIX
)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)

# Validation images are not augmented
val_gen = test_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

NUM_CLASSES = train_gen.num_classes

# =========================
# MODEL
# =========================
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = tf.keras.Model(base_model.input, outputs)

# =========================
# CALLBACKS (NEW 🔥)
# =========================
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=2,
        min_lr=1e-6
    )
]

# =========================
# COMPILE (Stage 1)
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN STAGE 1
# =========================
print("Stage 1 Training...")
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_STAGE1,
    callbacks=callbacks
)

# =========================
# FINE-TUNING
# =========================
print("Fine-tuning...")

for layer in base_model.layers[-100:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR * 0.1),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_STAGE2,
    callbacks=callbacks
)

# =========================
# EVALUATION
# =========================
print("Evaluating...")
model.evaluate(test_gen)

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)
model_path = f"models/effnet_seed{SEED}_lr{LR}.keras"
model.save(model_path)

print(f"Model saved at: {model_path}")