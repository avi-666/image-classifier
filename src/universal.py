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
    """Map any ImageNet class into an intuitive domain, icon, bin, and guide."""
    c = class_name.lower()

    # Animals & Pets
    animal_keywords = [
        "dog", "cat", "retriever", "terrier", "hound", "shepherd", "tabby",
        "poodle", "pug", "chihuahua", "husky", "bulldog", "spitz", "beagle",
        "bird", "parrot", "canary", "peacock", "flamingo", "owl", "eagle",
        "fish", "goldfish", "shark", "whale", "dolphin", "turtle", "frog",
        "horse", "elephant", "bear", "lion", "tiger", "leopard", "cheetah",
        "monkey", "gorilla", "chimpanzee", "rabbit", "hare", "hamster",
        "mouse", "rat", "squirrel", "snake", "lizard", "butterfly", "bee"
    ]
    if any(k in c for k in animal_keywords):
        return {
            "domain": "Living Animal / Pet",
            "icon": "🐾",
            "bin": "Living Being (Not Waste!)",
            "bin_color": "#16a34a",
            "bin_bg": "#dcfce7",
            "action": "Give water, food, and affection! This is a living creature, not waste.",
            "fact": "Pets reduce stress, increase dopamine, and improve cardiovascular health in humans.",
        }

    # Food, Fruits, Vegetables & Beverages
    food_keywords = [
        "apple", "banana", "orange", "lemon", "strawberry", "grape", "pineapple",
        "pizza", "burger", "sandwich", "hotdog", "burrito", "bagel", "pretzel",
        "bread", "pasta", "soup", "salad", "broccoli", "carrot", "cucumber",
        "mushroom", "corn", "potato", "french_loaf", "espresso", "coffee",
        "tea", "ice_cream", "cake", "cookie", "chocolate", "cheese", "egg"
    ]
    if any(k in c for k in food_keywords):
        return {
            "domain": "Food, Beverage & Organics",
            "icon": "🍎",
            "bin": "Green Compost Bin (Organic Waste)",
            "bin_color": "#15803d",
            "bin_bg": "#dcfce7",
            "action": "Consume before expiry if fresh. For leftover scraps, peelings, or waste, compost in your Green Organics Bin.",
            "fact": "Composting food waste prevents methane gas generation in landfills and creates nutrient-rich soil.",
        }

    # Electronics & Gadgets
    electronic_keywords = [
        "laptop", "notebook", "computer", "keyboard", "mouse", "desktop",
        "cellular", "telephone", "phone", "screen", "monitor", "television",
        "ipod", "radio", "speaker", "camera", "lens", "headphone", "earphone",
        "printer", "joystick", "remote", "modem", "hard_disc", "calculator"
    ]
    if any(k in c for k in electronic_keywords):
        return {
            "domain": "Electronics & Tech Hardware",
            "icon": "💻",
            "bin": "E-Waste Certified Collection Center",
            "bin_color": "#7c3aed",
            "bin_bg": "#f3e8ff",
            "action": "Do NOT discard in household trash. Electronics contain valuable gold, copper, and hazardous lithium batteries. Bring to an authorized e-waste drop-off.",
            "fact": "Recycling 1 million cell phones recovers 35,000 lbs of copper, 772 lbs of silver, and 75 lbs of gold.",
        }

    # Vehicles & Transportation
    vehicle_keywords = [
        "car", "automobile", "sports_car", "cab", "convertible", "jeep",
        "limousine", "minivan", "bus", "truck", "trailer", "ambulance",
        "bicycle", "mountain_bike", "motorcycle", "scooter", "airliner",
        "airplane", "helicopter", "boat", "canoe", "submarine", "train", "locomotive"
    ]
    if any(k in c for k in vehicle_keywords):
        return {
            "domain": "Vehicle & Transportation",
            "icon": "🚗",
            "bin": "Automotive Scrapyard / Maintenance Facility",
            "bin_color": "#0284c7",
            "bin_bg": "#e0f2fe",
            "action": "Keep in roadworthy condition. For end-of-life disposal, take to certified automotive dismantlers for safe oil, battery, and metal salvage.",
            "fact": "Nearly 86% of a vehicle's material content by weight is recycled and reused in new manufacturing.",
        }

    # Clothing, Apparel & Shoes
    clothing_keywords = [
        "shoe", "sneaker", "boot", "sandal", "sock", "glove", "hat", "cap",
        "shirt", "jersey", "t-shirt", "suit", "coat", "jacket", "jean",
        "dress", "skirt", "tie", "sunglasses", "backpack", "purse", "wallet", "umbrella"
    ]
    if any(k in c for k in clothing_keywords):
        return {
            "domain": "Apparel, Footwear & Accessories",
            "icon": "👟",
            "bin": "Textile Recycling / Clothing Donation Bin",
            "bin_color": "#d97706",
            "bin_bg": "#fef3c7",
            "action": "If still in wearable condition, donate to charity or thrift stores. Damaged textiles can be dropped into textile recycling boxes.",
            "fact": "Reusing clothes for just 9 extra months reduces their carbon, waste, and water footprints by 20-30%.",
        }

    # Furniture & Home Interior
    furniture_keywords = [
        "chair", "table", "desk", "sofa", "couch", "bed", "wardrobe",
        "bookcase", "lamp", "mirror", "clock", "pillow", "cushion", "rug", "curtain"
    ]
    if any(k in c for k in furniture_keywords):
        return {
            "domain": "Household Furniture & Interior",
            "icon": "🛋️",
            "bin": "Bulky Waste Collection / Furniture Donation",
            "bin_color": "#0891b2",
            "bin_bg": "#cffafe",
            "action": "Donate usable items. For broken furniture, schedule municipal bulky-waste collection or salvage timber/metal parts.",
            "fact": "Refurbishing existing furniture uses 80% less energy than manufacturing brand-new pieces.",
        }

    # Plants, Flora & Nature
    nature_keywords = [
        "flower", "rose", "daisy", "tulip", "orchid", "tree", "plant",
        "cactus", "grass", "leaf", "pot", "vase"
    ]
    if any(k in c for k in nature_keywords):
        return {
            "domain": "Flora, Plant & Nature",
            "icon": "🪴",
            "bin": "Garden / Green Compost",
            "bin_color": "#16a34a",
            "bin_bg": "#dcfce7",
            "action": "Water regularly and give adequate sunlight. For pruned dead branches or leaves, place in green yard-waste collection.",
            "fact": "Indoor houseplants can filter volatile organic compounds (VOCs) and significantly purify indoor air.",
        }

    # Recyclable Containers & Packaging
    packaging_keywords = [
        "bottle", "can", "carton", "box", "package", "packet", "wrapper",
        "container", "jar", "jug", "cup", "mug", "plate", "envelope"
    ]
    if any(k in c for k in packaging_keywords):
        return {
            "domain": "Packaging & Consumer Container",
            "icon": "📦",
            "bin": "Dry Recyclables Bin (Blue/Yellow/Green)",
            "bin_color": "#2563eb",
            "bin_bg": "#dbeafe",
            "action": "Empty liquids completely, rinse clean, and sort into paper, plastic, glass, or metal recycling bins.",
            "fact": "Recycling common consumer containers saves millions of barrels of oil and prevents plastic pollution.",
        }

    # Default / General Physical Object
    return {
        "domain": "General Real-World Object",
        "icon": "🔍",
        "bin": "Standard Sorting / Municipal Guidance",
        "bin_color": "#475569",
        "bin_bg": "#f1f5f9",
        "action": "Examine material composition (metal, plastic, wood, fiber) and sort according to your local municipal guidelines.",
        "fact": "Practicing the 3 R's — Reduce, Reuse, Recycle — helps conserve Earth's finite resources.",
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
