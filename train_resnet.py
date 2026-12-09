"""Train the custom ResNet (48x48 grayscale) and save models/resnet.keras.

Uses train_split/ for training and val/ for validation (made by
prepare_data/make_split.py).

Run from the repository root:  python train_resnet.py
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

IMG_SIZE = 48
BATCH_SIZE = 64

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    "train_split", target_size=(48,48),
    color_mode="grayscale", batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=True, seed=42
)

# Validation images are not augmented
val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    "val", target_size=(48,48),
    color_mode="grayscale", batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=False
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    "test", target_size=(48,48),
    color_mode="grayscale", batch_size=BATCH_SIZE,
    class_mode="categorical"
)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))

def res_block(x,f):
    s=x
    x=layers.Conv2D(f,3,padding='same')(x)
    x=layers.BatchNormalization()(x)
    x=layers.ReLU()(x)
    x=layers.Conv2D(f,3,padding='same')(x)
    x=layers.BatchNormalization()(x)
    if s.shape[-1]!=f:
        s=layers.Conv2D(f,1,padding='same')(s)
    x=layers.Add()([x,s])
    return layers.ReLU()(x)

inp=layers.Input((48,48,1))
x=layers.Conv2D(32,3,padding='same')(inp)
x=layers.BatchNormalization()(x)
x=layers.ReLU()(x)

x=res_block(x,32); x=layers.MaxPooling2D()(x)
x=res_block(x,64); x=layers.MaxPooling2D()(x)
x=res_block(x,128); x=layers.MaxPooling2D()(x)
x=res_block(x,256)

x=layers.GlobalAveragePooling2D()(x)
x=layers.Dense(256,activation='relu')(x)
x=layers.Dropout(0.4)(x)

out=layers.Dense(7,activation='softmax')(x)

model=models.Model(inp,out)

model.compile(
    optimizer=tf.keras.optimizers.Adam(3e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                     restore_best_weights=True)
]

model.fit(train_gen,validation_data=val_gen,
          epochs=30,class_weight=class_weights,callbacks=callbacks)

model.evaluate(test_gen)

os.makedirs("models",exist_ok=True)
model.save("models/resnet.keras")