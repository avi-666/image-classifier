"""Train and compare image classification models, then save the best one."""
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf  # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models  # pyright: ignore[reportMissingModuleSource]

DATA_DIR = Path(os.environ.get("DATA_DIR", "data/processed"))
MODEL_DIR = Path("models")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10


def load_data():
    """Load train/val/test sets. Class order is alphabetical by folder name."""
    kwargs = {"image_size": IMG_SIZE, "batch_size": BATCH_SIZE, "label_mode": "int"}
    train = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", shuffle=True, seed=42, **kwargs)
    val = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val", shuffle=False, **kwargs)
    test = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", shuffle=False, **kwargs)
    class_names = train.class_names
    auto = tf.data.AUTOTUNE
    return train.prefetch(auto), val.prefetch(auto), test.prefetch(auto), class_names


def augmentation():
    """Random changes applied only during training."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])


def build_cnn(num_classes):
    """Baseline: small CNN trained from scratch."""
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation()(inputs)
    x = layers.Rescaling(1 / 255)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="baseline_cnn")


def build_transfer(name, base_cls, num_classes, rescale=None):
    """Transfer learning with a frozen pretrained base."""
    base = base_cls(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation()(inputs)
    if rescale is not None:
        x = rescale(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name=name)


def train_model(model, train, val, lr=1e-3):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True)
    model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=[stop])


def evaluate(model, test, class_names):
    """Return test accuracy and confusion matrix."""
    y_true, y_pred = [], []
    for images, labels in test:
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(model.predict(images, verbose=0), axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    print(classification_report(y_true, y_pred, target_names=class_names))
    return (float((y_true == y_pred).mean()),
            confusion_matrix(y_true, y_pred).tolist())


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    train, val, test, class_names = load_data()
    n = len(class_names)
    print("Classes:", class_names)

    candidates = {
        "baseline_cnn": build_cnn(n),
        "mobilenetv2": build_transfer(
            "mobilenetv2", tf.keras.applications.MobileNetV2, n,
            rescale=layers.Rescaling(1 / 127.5, offset=-1)),
        "efficientnetb0": build_transfer(
            "efficientnetb0", tf.keras.applications.EfficientNetB0, n),
    }

    results, best_name, best_acc, best_model = {}, None, -1.0, None
    for name, model in candidates.items():
        print(f"\n=== Training {name} ===")
        train_model(model, train, val)
        acc, cm = evaluate(model, test, class_names)
        results[name] = {"test_accuracy": acc, "confusion_matrix": cm}
        if acc > best_acc:
            best_name, best_acc, best_model = name, acc, model

    best_model.save(MODEL_DIR / "best_model.keras")
    with open(MODEL_DIR / "results.json", "w") as f:
        json.dump({"best": best_name, "class_names": class_names,
                   "results": results}, f, indent=2)
    print(f"\nBest model: {best_name} ({best_acc:.3f}) saved to models/best_model.keras")


if __name__ == "__main__":
    main()