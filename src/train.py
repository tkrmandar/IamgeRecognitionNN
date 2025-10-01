"""
Image Recognition Neural Network — Step 2: Training & Evaluation
File: train.py

This script handles:
- Model training on CIFAR-10 (with augmentation & callbacks)
- Saving the best model checkpoint
- Plotting training history (accuracy/loss curves)
- Final evaluation on test set
- Generating classification report & confusion matrix

Usage:
    python train.py --epochs 30 --batch-size 64 --aug
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf

cifar10 = tf.keras.datasets.cifar10
to_categorical = tf.keras.utils.to_categorical

from data import build_model, preprocess, get_augmentation_generator, get_callbacks

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_and_prepare_data(test_size=0.1, random_state=42):
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = preprocess(x_train)
    x_test = preprocess(x_test)
    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)
    return (x_train, y_train), (x_test, y_test)


def plot_history(history, out_file="training_curves.png"):
    plt.figure(figsize=(12, 5))
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train acc')
    plt.plot(history.history['val_accuracy'], label='val acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_file)
    print(f"[INFO] Training curves saved to {out_file}")


def evaluate_model(model, x_test, y_test):
    print("\n[INFO] Evaluating model on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_classes, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    print("[INFO] Confusion matrix saved to confusion_matrix.png")


def main():
    parser = argparse.ArgumentParser(description="Step 2: Train & Evaluate CNN on CIFAR-10")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--aug', action='store_true', help='Enable data augmentation')
    parser.add_argument('--checkpoint', type=str, default='best_model.h5')
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = load_and_prepare_data()

    # Split validation from training
    val_split = 0.1
    val_size = int(len(x_train) * val_split)
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train2, y_train2 = x_train[val_size:], y_train[val_size:]

    print(f"Train: {x_train2.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

    model = build_model()
    cb = get_callbacks(checkpoint_path=args.checkpoint)

    if args.aug:
        datagen = get_augmentation_generator()
        datagen.fit(x_train2)
        history = model.fit(
            datagen.flow(x_train2, y_train2, batch_size=args.batch_size),
            steps_per_epoch=len(x_train2)//args.batch_size,
            epochs=args.epochs,
            validation_data=(x_val, y_val),
            callbacks=cb
        )
    else:
        history = model.fit(
            x_train2, y_train2,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_data=(x_val, y_val),
            callbacks=cb
        )

    plot_history(history)
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
