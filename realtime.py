"""Live assistive demo: detect the face in front of the webcam and say its emotion aloud.

Uses the same models and weights as the evaluated ensemble (run ensemble.py first
to create models/ensemble_weights.json). Speech runs in the background, so the
video keeps running while it talks. Press q to quit.

Run from the repository root:
    python realtime.py                      # webcam
    python realtime.py --source clip.mp4    # a video file instead of the webcam
"""
import argparse
import json
import subprocess
import sys
import threading
from collections import Counter, deque

import cv2
import numpy as np
import tensorflow as tf

MODELS = {
    "effnet_seed100": ("models/effnet_seed100_lr0.0005.keras", "effnet"),
    "effnet_seed42": ("models/effnet_seed42_lr0.001.keras", "effnet"),
    "resnet": ("models/resnet.keras", "resnet"),
}
WEIGHTS_FILE = "models/ensemble_weights.json"
LABELS_FILE = "models/class_indices.json"

BUFFER_SIZE = 15        # frames used to decide a stable emotion
MIN_CONFIDENCE = 0.6    # minimum ensemble confidence before speaking
COOLDOWN_FRAMES = 25    # frames to wait after speaking
# How each label is said aloud
SPOKEN = {"angry": "angry", "disgust": "disgusted", "fear": "afraid", "happy": "happy",
          "neutral": "neutral", "sad": "sad", "surprise": "surprised"}


class Speaker:
    """Speaks in a background thread and skips new phrases while still talking."""

    def __init__(self):
        self._busy = threading.Event()

    def say(self, text):
        if self._busy.is_set():
            return False
        self._busy.set()
        threading.Thread(target=self._run, args=(text,), daemon=True).start()
        return True

    def _run(self, text):
        try:
            if sys.platform == "darwin":
                subprocess.run(["say", text], check=False)   # built-in macOS voice
            else:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 160)
                engine.say(text)
                engine.runAndWait()
        finally:
            self._busy.clear()


def load_weights():
    try:
        with open(WEIGHTS_FILE) as f:
            weights = json.load(f)["weights"]
    except FileNotFoundError:
        sys.exit(f"{WEIGHTS_FILE} not found: run `python ensemble.py` first.")
    missing = set(MODELS) - set(weights)
    if missing:
        sys.exit(f"{WEIGHTS_FILE} has no weight for: {', '.join(sorted(missing))}")
    return weights


def preprocess(face_gray, kind):
    if kind == "resnet":
        x = cv2.resize(face_gray, (48, 48)).astype("float32") / 255.0
        return x.reshape(1, 48, 48, 1)
    x = cv2.cvtColor(cv2.resize(face_gray, (224, 224)), cv2.COLOR_GRAY2RGB).astype("float32")
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    return x.reshape(1, 224, 224, 3)


def main():
    parser = argparse.ArgumentParser(description="Emotion Voice Assist live demo")
    parser.add_argument("--source", default="0",
                        help="webcam index (default 0) or path to a video file")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    weights = load_weights()
    models = {name: tf.keras.models.load_model(path) for name, (path, _) in MODELS.items()}
    with open(LABELS_FILE) as f:
        labels = {v: k for k, v in json.load(f).items()}

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open {'the webcam' if isinstance(source, int) else source}.")
    # Play video files at their own speed rather than as fast as possible.
    fps = cap.get(cv2.CAP_PROP_FPS) if isinstance(source, str) else 0
    frame_ms = int(1000 / fps) if fps and fps > 0 else 1

    speaker = Speaker()
    history = deque(maxlen=BUFFER_SIZE)
    last_spoken, cooldown = None, 0
    print("Emotion assistive system running. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            # Follow the largest face, i.e. the person closest to the camera.
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face = gray[y:y + h, x:x + w]
            inputs = {kind: preprocess(face, kind) for kind in ("effnet", "resnet")}
            probs = sum(weights[name] * models[name](inputs[kind], training=False).numpy()
                        for name, (_, kind) in MODELS.items())
            idx = int(np.argmax(probs))
            emotion, confidence = labels[idx], float(np.max(probs))
            history.append(emotion)

            if len(history) == BUFFER_SIZE and cooldown == 0:
                stable = Counter(history).most_common(1)[0][0]
                if confidence >= MIN_CONFIDENCE and stable != last_spoken:
                    if speaker.say(f"The person looks {SPOKEN[stable]}"):
                        last_spoken, cooldown = stable, COOLDOWN_FRAMES

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{emotion} {confidence:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            history.clear()

        if cooldown > 0:
            cooldown -= 1

        cv2.imshow("Emotion Voice Assist", frame)
        if cv2.waitKey(frame_ms) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
