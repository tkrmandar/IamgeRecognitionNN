"""
Image Recognition Neural Network — Step 3: Model Export & Inference Helpers
File: model_utils.py

This module handles:
- Saving & loading the trained model (SavedModel and H5 formats)
- Preprocessing custom images for inference
- Running predictions on single or multiple images

Usage:
    from model_utils import load_model, predict_image
    model = load_model("best_model.h5")
    label, probs = predict_image(model, "sample.png")
    print(label, probs)
"""

import os
import numpy as np
import cv2
import tensorflow as tf

keras_load_model = tf.keras.models.load_model

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# -------------------------
# Save & Load utilities
# -------------------------
def save_model(model, path="saved_model", h5_path="model.h5"):
    """Save model in both TensorFlow SavedModel and H5 format."""
    print(f"[INFO] Saving model to {path} and {h5_path} ...")
    model.save(path, save_format="tf")
    model.save(h5_path)
    print("[INFO] Model saved successfully.")


def load_model(path="best_model.h5"):
    """Load model from given path."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    print(f"[INFO] Loading model from {path} ...")
    model = keras_load_model(path)
    return model


# -------------------------
# Inference utilities
# -------------------------
def preprocess_image(img_path, target_size=(32, 32)):
    """Load and preprocess an image for CIFAR-10 model."""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)  # add batch dimension
    return img


def predict_image(model, img_path):
    """Predict label and probabilities for a single image."""
    img = preprocess_image(img_path)
    preds = model.predict(img, verbose=0)[0]
    label_idx = np.argmax(preds)
    label = CLASS_NAMES[label_idx]
    return label, preds


def predict_batch(model, img_paths):
    """Predict labels for multiple images."""
    results = {}
    for path in img_paths:
        try:
            label, preds = predict_image(model, path)
            results[path] = {
                "label": label,
                "probs": preds.tolist()
            }
        except Exception as e:
            results[path] = {"error": str(e)}
    return results


# -------------------------
# CLI for quick testing
# -------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Step 3: Inference Helper")
    parser.add_argument("--model", type=str, default="best_model.h5", help="Path to model file")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    model = load_model(args.model)
    label, probs = predict_image(model, args.image)
    print("Predicted:", label)
    print("Probabilities:", probs)