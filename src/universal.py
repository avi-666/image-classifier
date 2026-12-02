"""Universal AI Object Identifier & Smart Guide Module.

Classifies any real-world object using 1,000 ImageNet categories,
while cross-referencing with our specialized waste sorting model.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG_SIZE = (224, 224)

# Global model caches
_universal_model: Any | None = None
_waste_model: Any | None = None


def get_universal_model() -> Any:
    """Load or return cached MobileNetV2 pre-trained on ImageNet."""
    global _universal_model
    if _universal_model is None:
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

        _universal_model = MobileNetV2(weights="imagenet")
    return _universal_model


def get_waste_model() -> Any:
    """Load or return cached custom waste sorting model."""
    global _waste_model
    if _waste_model is None:
        from src.predict import load_model

        _waste_model = load_model()
    return _waste_model


def format_class_name(raw_name: str) -> str:
    """Convert raw ImageNet class name into clean human-readable title."""
    return raw_name.replace("_", " ").title()


def determine_domain_and_guide(class_name: str) -> dict[str, str]:
    """Map any ImageNet class into a human-friendly category and practical guidance."""
    c = class_name.lower()

    # Animals & Pets
    animal_keywords = [
        "dog", "cat", "retriever", "terrier", "hound", "shepherd", "tabby",
        "poodle", "pug", "chihuahua", "husky", "bulldog", "spitz", "beagle",
        "bird", "parrot", "canary", "peacock", "flamingo", "owl", "eagle",
        "fish", "goldfish", "shark", "whale", "dolphin", "turtle", "frog",
        "horse", "elephant", "bear", "lion", "tiger", "leopard", "cheetah",
        "monkey", "gorilla", "chimpanzee", "rabbit", "hare", "hamster",
        "mouse", "rat", "squirrel", "snake", "lizard", "butterfly", "bee",
        "persian", "siamese", "egyptian_cat", "spaniel", "collie", "corgi",
    ]
    if any(k in c for k in animal_keywords):
        return {
            "domain": "Animal or pet",
            "icon": "🐾",
            "bin": "Living animal — keep safe and cared for",
            "bin_color": "#16a34a",
            "bin_bg": "#dcfce7",
            "action": "Make sure they have fresh water, food, and a safe environment.",
            "fact": "Spending time around pets is linked to lower stress and better everyday mood.",
        }

    # Food, Fruits, Vegetables & Beverages
    food_keywords = [
        "apple", "banana", "orange", "lemon", "strawberry", "grape", "pineapple",
        "pizza", "burger", "sandwich", "hotdog", "burrito", "bagel", "pretzel",
        "bread", "pasta", "soup", "salad", "broccoli", "carrot", "cucumber",
        "mushroom", "corn", "potato", "french_loaf", "espresso", "coffee",
        "tea", "ice_cream", "cake", "cookie", "chocolate", "cheese", "egg",
        "granny_smith", "pomegranate", "fig", "mango", "guava", "bell_pepper",
    ]
    if any(k in c for k in food_keywords):
        return {
            "domain": "Food & drink",
            "icon": "🍎",
            "bin": "Green compost bin (for scraps or leftovers)",
            "bin_color": "#15803d",
            "bin_bg": "#dcfce7",
            "action": "Enjoy while fresh. When tossing peels, cores, or leftovers, put them in compost rather than general trash.",
            "fact": "Composting food scraps keeps methane out of landfills and enriches garden soil.",
        }

    # Electronics & Gadgets
    electronic_keywords = [
        "laptop", "notebook", "computer", "keyboard", "mouse", "desktop",
        "cellular", "telephone", "phone", "screen", "monitor", "television",
        "ipod", "radio", "speaker", "camera", "lens", "headphone", "earphone",
        "printer", "joystick", "remote", "modem", "hard_disc", "calculator",
        "hand-held_computer", "reflex_camera",
    ]
    if any(k in c for k in electronic_keywords):
        return {
            "domain": "Electronics",
            "icon": "💻",
            "bin": "E-waste drop-off (do not put in household trash)",
            "bin_color": "#7c3aed",
            "bin_bg": "#f3e8ff",
            "action": "Take old or broken devices to an authorized e-waste center or electronics store trade-in—batteries and circuit boards shouldn't go to landfills.",
            "fact": "Circuit boards contain recoverable copper, silver, and gold that can be reused in new hardware.",
        }

    # Vehicles & Transportation
    vehicle_keywords = [
        "car", "automobile", "sports_car", "cab", "convertible", "jeep",
        "limousine", "minivan", "bus", "truck", "trailer", "ambulance",
        "bicycle", "mountain_bike", "motorcycle", "scooter", "airliner",
        "airplane", "helicopter", "boat", "canoe", "submarine", "train", "locomotive",
    ]
    if any(k in c for k in vehicle_keywords):
        return {
            "domain": "Vehicle & transport",
            "icon": "🚗",
            "bin": "Auto salvage or repair shop",
            "bin_color": "#0284c7",
            "bin_bg": "#e0f2fe",
            "action": "Keep up with regular servicing. Scrap parts, tires, and used oil should go through licensed automotive recyclers.",
            "fact": "Over 80% of a typical car's steel and aluminum is recycled when retired.",
        }

    # Clothing, Apparel & Shoes
    clothing_keywords = [
        "shoe", "sneaker", "boot", "sandal", "sock", "glove", "hat", "cap",
        "shirt", "jersey", "t-shirt", "suit", "coat", "jacket", "jean",
        "dress", "skirt", "tie", "sunglasses", "backpack", "purse", "wallet", "umbrella",
        "running_shoe", "sweatshirt", "cardigan",
    ]
    if any(k in c for k in clothing_keywords):
        return {
            "domain": "Clothing & accessories",
            "icon": "👟",
            "bin": "Donation drop-off or textile recycling",
            "bin_color": "#d97706",
            "bin_bg": "#fef3c7",
            "action": "If it's still wearable, donate or pass it on. Worn-out fabrics can go into local textile recycling bins.",
            "fact": "Extending a garment's life by just nine months cuts its carbon and water footprint by about a quarter.",
        }

    # Furniture & Home Interior
    furniture_keywords = [
        "chair", "table", "desk", "sofa", "couch", "bed", "wardrobe",
        "bookcase", "lamp", "mirror", "clock", "pillow", "cushion", "rug", "curtain",
    ]
    if any(k in c for k in furniture_keywords):
        return {
            "domain": "Home & furniture",
            "icon": "🛋️",
            "bin": "Donation pickup or bulky-item collection",
            "bin_color": "#0891b2",
            "bin_bg": "#cffafe",
            "action": "Good-condition pieces can go to local charities or secondhand marketplaces; broken items go via municipal bulky pickup.",
            "fact": "Repairing or refinishing furniture uses roughly 80% less energy than building new pieces from scratch.",
        }

    # Plants, Flora & Nature
    nature_keywords = [
        "flower", "rose", "daisy", "tulip", "orchid", "tree", "plant",
        "cactus", "grass", "leaf", "pot", "vase",
    ]
    if any(k in c for k in nature_keywords):
        return {
            "domain": "Plants & nature",
            "icon": "🪴",
            "bin": "Garden compost or green yard waste",
            "bin_color": "#16a34a",
            "bin_bg": "#dcfce7",
            "action": "Pruned stems, dried leaves, and dead blooms break down cleanly in yard-waste bins or home compost.",
            "fact": "Houseplants naturally trap dust and add a bit of humidity to indoor rooms.",
        }

    # Recyclable Containers & Packaging
    packaging_keywords = [
        "bottle", "can", "carton", "box", "package", "packet", "wrapper",
        "container", "jar", "jug", "cup", "mug", "plate", "envelope",
        "water_bottle", "pop_bottle", "beer_bottle", "wine_bottle", "pill_bottle",
    ]
    if any(k in c for k in packaging_keywords):
        return {
            "domain": "Packaging & containers",
            "icon": "📦",
            "bin": "Dry recycling bin (plastic, glass, metal, or paper)",
            "bin_color": "#2563eb",
            "bin_bg": "#dbeafe",
            "action": "Empty and give it a quick rinse first, then sort into plastic, glass, metal, or paper recycling.",
            "fact": "Rinsing containers stops food residue from spoiling an entire batch of recyclables.",
        }

    # Default / General Physical Object
    return {
        "domain": "Everyday item",
        "icon": "🔍",
        "bin": "Check material before tossing",
        "bin_color": "#475569",
        "bin_bg": "#f1f5f9",
        "action": "Look at what it's mostly made of (metal, plastic, wood, or paper) and sort it according to your local recycling rules.",
        "fact": "Keeping clean recyclables separate from wet trash makes sorting far more effective.",
    }


def universal_classify(image: Image.Image) -> dict[str, Any]:
    """Identify any uploaded image using ImageNet + specialized waste model."""
    from tensorflow.keras.applications.mobilenet_v2 import (
        decode_predictions,
        preprocess_input,
    )

    # Prepare image
    rgb_img = image.convert("RGB")
    resized = rgb_img.resize(IMG_SIZE)
    arr = np.array(resized, dtype=np.float32)
    input_tensor = preprocess_input(np.expand_dims(arr, axis=0))

    # 1. Run Universal 1,000-class Model
    model_u = get_universal_model()
    preds_u = model_u.predict(input_tensor, verbose=0)
    decoded = decode_predictions(preds_u, top=5)[0]

    # Best universal prediction
    _, top_class, top_conf = decoded[0]
    top_name = format_class_name(top_class)
    guide = determine_domain_and_guide(top_class)

    # Top 3 Alternatives
    top_alternatives = []
    for _, alt_class, alt_conf in decoded[1:4]:
        alt_guide = determine_domain_and_guide(alt_class)
        top_alternatives.append({
            "name": format_class_name(alt_class),
            "confidence": round(float(alt_conf), 4),
            "icon": alt_guide["icon"],
        })

    # 2. Run Waste Sorting Model for Cross-Verification
    waste_result = {}
    try:
        from src.predict import classify_image

        w_res = classify_image(rgb_img, model=get_waste_model())
        waste_result = {
            "waste_category": str(w_res["prediction"]).title(),
            "waste_confidence": round(float(w_res["confidence"]), 4),
            "waste_top3": w_res.get("top3", []),
        }
    except (OSError, ValueError, RuntimeError, TypeError):
        waste_result = {
            "waste_category": "General",
            "waste_confidence": 0.5,
            "waste_top3": [],
        }

    return {
        "object_name": top_name,
        "confidence": round(float(top_conf), 4),
        "domain": guide["domain"],
        "icon": guide["icon"],
        "target_bin": guide["bin"],
        "bin_color": guide["bin_color"],
        "bin_bg": guide["bin_bg"],
        "action": guide["action"],
        "fact": guide["fact"],
        "top_alternatives": top_alternatives,
        "waste_info": waste_result,
    }
