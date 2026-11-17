"""
src/preprocess.py - data cleaning, resize, split, augmentation (TensorFlow/Keras)

Input:   data/raw/<class>/*.jpg
Output:  data/processed/{train,val,test}/<class>/*.jpg

Run (only needed once, where data/raw exists):  python src/preprocess.py
"""
import hashlib
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

RAW = Path("data/raw")
CLEAN = Path("data/clean")
OUT = Path("data/processed")
SIZE = (224, 224)
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def clean_and_resize():
    """Remove corrupt + duplicate images, resize everything to 224x224."""
    if CLEAN.exists():
        shutil.rmtree(CLEAN)
    seen = set()
    corrupt = dup = kept = 0
    for cls_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        out_dir = CLEAN / cls_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = 0
        for f in sorted(cls_dir.rglob("*")):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    img = im.convert("RGB").resize(SIZE)
            except (UnidentifiedImageError, OSError, ValueError):
                corrupt += 1
                continue
            h = hashlib.md5(img.tobytes()).hexdigest()
            if h in seen:
                dup += 1
                continue
            seen.add(h)
            img.save(out_dir / f"{cls_dir.name}_{idx:05d}.jpg", quality=95)
            idx += 1
            kept += 1
    print(f"Kept: {kept} | Corrupt removed: {corrupt} | Duplicates removed: {dup}")


def split_dataset():
    """70/15/15 split, done separately per class (class-wise balanced)."""
    if OUT.exists():
        shutil.rmtree(OUT)
    random.seed(SEED)
    for cls_dir in sorted(p for p in CLEAN.iterdir() if p.is_dir()):
        files = sorted(cls_dir.glob("*.jpg"))
        random.shuffle(files)
        n = len(files)
        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])
        parts = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, items in parts.items():
            dest = OUT / split / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, dest / f.name)
        print(f"{cls_dir.name}: train={len(parts['train'])} "
              f"val={len(parts['val'])} test={len(parts['test'])}")


# ---------- Augmentation (use on TRAIN data only) ----------
_AUG = None


def get_augmentation():
    """Flip, rotation (~20 deg), zoom, contrast."""
    global _AUG
    if _AUG is None:
        try:
            tf = __import__("tensorflow")
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for image augmentation. "
                "Install it in the active environment (for example: `pip install tensorflow`)."
            ) from exc

        _AUG = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])
    return _AUG


def augment(images):
    """images: array of shape (N, 224, 224, 3). Returns augmented copy."""
    return get_augmentation()(images, training=True).numpy()


# ---------- Preprocess one new image (for testing / prediction) ----------
def preprocess_image(path):
    """Returns float32 array of shape (1, 224, 224, 3), values in 0-255.

    The saved model applies its own rescaling layer, so pixels stay unscaled.
    """
    img = Image.open(path).convert("RGB").resize(SIZE)
    arr = np.asarray(img, dtype="float32")
    return np.expand_dims(arr, axis=0)


if __name__ == "__main__":
    clean_and_resize()
    split_dataset()
    print("Done -> data/processed/train|val|test/")