"""Tune the ensemble weights on a held-out split, then evaluate on the test set.

The weights are searched on val/, the mixed validation split made by
prepare_data/make_split.py, never on the images the models were trained on.
The chosen weights are saved to models/ensemble_weights.json for realtime.py, and
the test results are saved to results/.

Run from the repository root:  python ensemble.py
"""
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Models in the ensemble: name -> (file, input type)
MODELS = {
    "effnet_seed100": ("models/effnet_seed100_lr0.0005.keras", "effnet"),
    "effnet_seed42": ("models/effnet_seed42_lr0.001.keras", "effnet"),
    "resnet": ("models/resnet.keras", "resnet"),
}
STEP = 0.05       # grid step for the weight search
BATCH_SIZE = 32


def make_generator(directory, kind):
    """Return a non-shuffled, non-augmented generator for one input type."""
    if kind == "effnet":
        gen = ImageDataGenerator(preprocessing_function=preprocess_input)
        size, mode = (224, 224), "rgb"
    else:
        gen = ImageDataGenerator(rescale=1.0 / 255)
        size, mode = (48, 48), "grayscale"
    return gen.flow_from_directory(directory, target_size=size, color_mode=mode,
                                   batch_size=BATCH_SIZE, class_mode="categorical",
                                   shuffle=False)


def predict_all(models, directory):
    """Predict with every model on the same images; return probs, labels, class names."""
    gens = {kind: make_generator(directory, kind)
            for kind in {kind for _, kind in MODELS.values()}}
    names = list(gens.values())
    for g in names[1:]:
        assert g.filenames == names[0].filenames, "input pipelines saw different images"
    probs = {name: models[name].predict(gens[kind], verbose=1)
             for name, (_, kind) in MODELS.items()}
    ref = names[0]
    labels = [k for k, _ in sorted(ref.class_indices.items(), key=lambda kv: kv[1])]
    return probs, ref.classes, labels


def weight_grid(n, step):
    """All weight vectors of length n on the simplex with the given step."""
    k = int(round(1 / step))
    def rec(remaining, slots):
        if slots == 1:
            yield (remaining,)
            return
        for i in range(remaining + 1):
            for rest in rec(remaining - i, slots - 1):
                yield (i,) + rest
    for combo in rec(k, n):
        yield np.array(combo) / k


def combine(probs, names, w):
    return sum(wi * probs[name] for wi, name in zip(w, names))


def main():
    names = list(MODELS)
    models = {name: tf.keras.models.load_model(path) for name, (path, _) in MODELS.items()}

    print("\nPredicting on the validation set (val/)...")
    val_probs, y_val, labels = predict_all(models, "val")

    print("Searching ensemble weights...")
    best_w, best_acc = None, -1.0
    for w in weight_grid(len(names), STEP):
        acc = float(np.mean(np.argmax(combine(val_probs, names, w), axis=1) == y_val))
        if acc > best_acc:
            best_w, best_acc = w, acc
    weights = {name: round(float(wi), 4) for name, wi in zip(names, best_w)}
    print("Best weights:", weights, "validation accuracy: %.4f" % best_acc)

    print("\nPredicting on the test set...")
    test_probs, y_test, labels = predict_all(models, "test")
    y_pred = np.argmax(combine(test_probs, names, best_w), axis=1)

    results = {
        "weights": weights,
        "validation_accuracy": round(best_acc, 4),
        "test_accuracy": round(float(np.mean(y_pred == y_test)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "single_model_test_accuracy": {
            name: round(float(np.mean(np.argmax(test_probs[name], axis=1) == y_test)), 4)
            for name in names},
        "test_images": int(len(y_test)),
        "classification_report": classification_report(
            y_test, y_pred, target_names=labels, output_dict=True),
        "confusion_matrix": {"labels": labels,
                             "rows_true_cols_pred": confusion_matrix(y_test, y_pred).tolist()},
    }

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("models/ensemble_weights.json", "w") as f:
        json.dump({"weights": weights, "validation_accuracy": round(best_acc, 4)}, f, indent=2)

    print("\nTest accuracy: %.4f   macro F1: %.4f"
          % (results["test_accuracy"], results["test_macro_f1"]))
    print("Single models:", results["single_model_test_accuracy"])
    print(classification_report(y_test, y_pred, target_names=labels))
    print("Saved results/metrics.json and models/ensemble_weights.json")


if __name__ == "__main__":
    main()
