import sys
from pathlib import Path

sys.path.append("src")
from preprocess import preprocess_image, augment

for f in sorted(Path("test_images").glob("*")):
    try:
        x = preprocess_image(f)
        a = augment(x)
        print(f"OK    {f.name}: {x.shape}, min={x.min():.2f}, max={x.max():.2f}, augmented={a.shape}")
    except Exception as e:
        print(f"FAIL  {f.name}: {e}")