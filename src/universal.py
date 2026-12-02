"""Universal Multi-Engine Visual Identifier.

Combines:
1. MediaPipe BlazeFace (human face / portrait detection)
2. MediaPipe EfficientDet-Lite0 (80-class COCO multi-object & person detection)
3. MobileNetV2 ImageNet (1,000 fine-grained object, animal, food & item classes)
4. Custom 6-class recycling model (models/best_model.keras) for packaging sorting
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
OBJ_MODEL_PATH = MODELS_DIR / "efficientdet_lite0.tflite"

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
OBJ_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/int8/1/efficientdet_lite0.tflite"
)

IMG_SIZE = (224, 224)

# Global model caches
_universal_model: Any | None = None
_waste_model: Any | None = None
_face_detector: Any | None = None
_object_detector: Any | None = None

# ImageNet classes that imply a human is the primary subject in the photo
HUMAN_IMAGENET_CLASSES = {
    "groom",
    "scuba_diver",
    "ballplayer",
    "academic_gown",
    "military_uniform",
    "lab_coat",
    "kimono",
    "bikini",
    "maillot",
    "swimming_trunks",
}


def _ensure_tflite_model(path: Path, url: str) -> Path | None:
    """Ensure a TFLite task model exists on disk, downloading if needed."""
    if path.exists():
        return path
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
        return path
    except OSError:
        return None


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


def get_face_detector() -> Any | None:
    """Load or return cached MediaPipe BlazeFace detector."""
    global _face_detector
    if _face_detector is None:
        model_path = _ensure_tflite_model(FACE_MODEL_PATH, FACE_MODEL_URL)
        if model_path is None:
            return None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=0.55,
            )
            _face_detector = vision.FaceDetector.create_from_options(options)
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
    return _face_detector


def get_object_detector() -> Any | None:
    """Load or return cached MediaPipe EfficientDet-Lite0 COCO object detector."""
    global _object_detector
    if _object_detector is None:
        model_path = _ensure_tflite_model(OBJ_MODEL_PATH, OBJ_MODEL_URL)
        if model_path is None:
            return None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.ObjectDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                score_threshold=0.35,
                max_results=8,
            )
            _object_detector = vision.ObjectDetector.create_from_options(options)
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
    return _object_detector


def warmup_detectors() -> None:
    """Preload face, object, and universal models into memory."""
    get_universal_model()
    get_face_detector()
    get_object_detector()


def format_class_name(raw_name: str) -> str:
    """Convert raw ImageNet/COCO class name into clean human-readable title."""
    return raw_name.replace("_", " ").strip().title()


def _detect_faces_and_objects(
    rgb_img: Image.Image,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Run MediaPipe face and multi-object detectors on an RGB PIL image."""
    face_scores: list[float] = []
    detected_objs: list[dict[str, Any]] = []

    try:
        import mediapipe as mp
    except ImportError:
        return face_scores, detected_objs

    img_arr = np.asarray(rgb_img, dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_arr)
    img_area = max(1, rgb_img.width * rgb_img.height)

    face_det = get_face_detector()
    if face_det is not None:
        try:
            f_res = face_det.detect(mp_image)
            for det in f_res.detections:
                if det.categories:
                    face_scores.append(float(det.categories[0].score))
        except (RuntimeError, ValueError, TypeError):
            pass

    obj_det = get_object_detector()
    if obj_det is not None:
        try:
            o_res = obj_det.detect(mp_image)
            for det in o_res.detections:
                if not det.categories:
                    continue
                cat = det.categories[0]
                bbox = det.bounding_box
                area_ratio = float(bbox.width * bbox.height) / img_area
                detected_objs.append(
                    {
                        "raw_name": str(cat.category_name).lower(),
                        "name": format_class_name(str(cat.category_name)),
                        "score": float(cat.score),
                        "area_ratio": round(area_ratio, 4),
                    }
                )
        except (RuntimeError, ValueError, TypeError):
            pass

    detected_objs.sort(key=lambda item: item["score"], reverse=True)
    return face_scores, detected_objs


def determine_domain_and_guide(class_name: str) -> dict[str, str]:
    """Map any object class into a human-friendly category and practical guidance."""
    c = class_name.lower()

    # Humans / People
    if c in {"person", "people", "human"} or any(
        k in c for k in ("person", "people", "human")
    ) or c in HUMAN_IMAGENET_CLASSES:
        return {
            "domain": "People & portraits",
            "icon": "🧑",
            "bin": "Living person detected in this photo",
            "bin_color": "#0F766E",
            "bin_bg": "#F0FDFA",
            "action": "Recognized a human subject based on facial features or body posture.",
            "fact": "Processed locally on your machine — photos are never stored or uploaded externally.",
        }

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
        "sheep", "cow", "zebra", "giraffe",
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
        "pizza", "burger", "sandwich", "hotdog", "hot dog", "burrito", "bagel", "pretzel",
        "bread", "pasta", "soup", "salad", "broccoli", "carrot", "cucumber",
        "mushroom", "corn", "potato", "french_loaf", "espresso", "coffee",
        "tea", "ice_cream", "cake", "donut", "cookie", "chocolate", "cheese", "egg",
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
        "cellular", "cell phone", "telephone", "phone", "screen", "monitor", "television",
        "tv", "ipod", "radio", "speaker", "camera", "lens", "headphone", "earphone",
        "printer", "joystick", "remote", "modem", "hard_disc", "calculator",
        "hand-held_computer", "reflex_camera", "microwave", "oven", "toaster", "refrigerator",
        "hair drier",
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
        "dress", "skirt", "tie", "sunglasses", "backpack", "purse", "handbag",
        "suitcase", "wallet", "umbrella", "running_shoe", "sweatshirt", "cardigan",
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
        "chair", "table", "dining table", "desk", "sofa", "couch", "bed", "wardrobe",
        "bookcase", "lamp", "mirror", "clock", "pillow", "cushion", "rug", "curtain",
        "toilet", "sink",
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
        "potted plant", "cactus", "grass", "leaf", "pot", "vase",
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
        "container", "jar", "jug", "cup", "mug", "wine glass", "plate", "bowl",
        "envelope", "book", "water_bottle", "pop_bottle", "beer_bottle",
        "wine_bottle", "pill_bottle",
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
    """Identify any photo: humans, animals, objects, scenes, and waste materials."""
    from tensorflow.keras.applications.mobilenet_v2 import (
        decode_predictions,
        preprocess_input,
    )

    rgb_img = image.convert("RGB")

    # 1. Detect faces & COCO bounding-box objects (handles humans & multi-object scenes)
    face_scores, coco_objs = _detect_faces_and_objects(rgb_img)

    # 2. Run 1,000-class ImageNet MobileNetV2
    resized = rgb_img.resize(IMG_SIZE)
    arr = np.array(resized, dtype=np.float32)
    input_tensor = preprocess_input(np.expand_dims(arr, axis=0))
    model_u = get_universal_model()
    preds_u = model_u.predict(input_tensor, verbose=0)
    decoded = decode_predictions(preds_u, top=5)[0]

    _, top_imagenet_raw, top_imagenet_conf = decoded[0]
    top_imagenet_conf = float(top_imagenet_conf)
    top_imagenet_name = format_class_name(top_imagenet_raw)

    # Check human presence across face detector, COCO person detector, and human ImageNet tags
    person_dets = [obj for obj in coco_objs if obj["raw_name"] == "person"]
    non_person_dets = [obj for obj in coco_objs if obj["raw_name"] != "person"]
    max_face = max(face_scores) if face_scores else 0.0
    max_person_obj = max((p["score"] for p in person_dets), default=0.0)
    max_person_area = max((p["area_ratio"] for p in person_dets), default=0.0)
    imagenet_is_human = top_imagenet_raw.lower() in HUMAN_IMAGENET_CLASSES

    has_prominent_human = (
        max_face >= 0.55
        or max_person_obj >= 0.48
        or (person_dets and max_person_area >= 0.15)
        or (imagenet_is_human and top_imagenet_conf >= 0.40)
    )

    extra_objects: list[str] = []

    if has_prominent_human:
        people_count = max(len(face_scores), len(person_dets), 1)
        primary_conf = max(max_face, max_person_obj, top_imagenet_conf if imagenet_is_human else 0.72)
        if people_count == 1:
            primary_name = "Person"
            action_override = "Detected 1 person in this photo."
        else:
            primary_name = f"People ({people_count} detected)"
            action_override = f"Detected {people_count} people in this photo."

        guide = determine_domain_and_guide("person")
        guide["action"] = action_override

        # Collect distinct non-person objects spotted in the same photo
        seen = set()
        for obj in non_person_dets:
            if obj["score"] >= 0.38 and obj["name"] not in seen:
                seen.add(obj["name"])
                extra_objects.append(obj["name"])

        top_alternatives = []
        for _, alt_class, alt_conf in decoded[:3]:
            alt_name = format_class_name(alt_class)
            if alt_class.lower() not in HUMAN_IMAGENET_CLASSES and float(alt_conf) >= 0.08:
                top_alternatives.append(
                    {
                        "name": alt_name,
                        "confidence": round(float(alt_conf), 4),
                        "icon": determine_domain_and_guide(alt_class)["icon"],
                    }
                )
    else:
        # Pick best between COCO object detection and fine-grained ImageNet classification
        best_coco = coco_objs[0] if coco_objs else None
        use_coco = False
        if best_coco is not None and (
            (best_coco["score"] >= 0.50 and top_imagenet_conf < 0.45)
            or (best_coco["score"] >= 0.70 and top_imagenet_conf < 0.30)
        ):
            use_coco = True

        if use_coco and best_coco is not None:
            primary_name = best_coco["name"]
            primary_conf = best_coco["score"]
            guide = determine_domain_and_guide(best_coco["raw_name"])
            top_alternatives = [
                {
                    "name": format_class_name(c_raw),
                    "confidence": round(float(c_conf), 4),
                    "icon": determine_domain_and_guide(c_raw)["icon"],
                }
                for _, c_raw, c_conf in decoded[:3]
                if format_class_name(c_raw).lower() != primary_name.lower()
            ]
        else:
            primary_name = top_imagenet_name
            primary_conf = top_imagenet_conf
            guide = determine_domain_and_guide(top_imagenet_raw)
            top_alternatives = [
                {
                    "name": format_class_name(alt_class),
                    "confidence": round(float(alt_conf), 4),
                    "icon": determine_domain_and_guide(alt_class)["icon"],
                }
                for _, alt_class, alt_conf in decoded[1:4]
            ]

        # Collect other objects detected in the scene
        seen = {primary_name.lower()}
        for obj in coco_objs:
            if obj["score"] >= 0.38 and obj["name"].lower() not in seen:
                seen.add(obj["name"].lower())
                extra_objects.append(obj["name"])

    # 3. Cross-check specialized 6-class recycling classifier
    waste_result: dict[str, Any] = {}
    try:
        from src.predict import classify_image

        w_res = classify_image(rgb_img, model=get_waste_model())
        waste_result = {
            "waste_category": str(w_res["prediction"]).title(),
            "waste_confidence": round(float(w_res["confidence"]), 4),
            "waste_top3": w_res.get("top3", []),
        }
        # Enrich bin guidance when it's clearly a recyclable container/packaging
        if (
            not has_prominent_human
            and guide["domain"] in ("Packaging & containers", "Everyday item")
            and waste_result["waste_confidence"] >= 0.72
            and not w_res.get("dummy_mode", False)
        ):
            w_cat = waste_result["waste_category"]
            bin_map = {
                "Cardboard": "Blue recycling bin (flatten boxes first)",
                "Paper": "Blue recycling bin (keep clean and dry)",
                "Glass": "Green glass recycling bin (rinse clean)",
                "Metal": "Yellow/metal recycling bin (rinse cans)",
                "Plastic": "Yellow plastic recycling bin (empty and rinse)",
                "Trash": "General waste bin (non-recyclable)",
            }
            if w_cat in bin_map:
                guide["bin"] = f"{bin_map[w_cat]} · looks like {w_cat.lower()}"
    except (OSError, ValueError, RuntimeError, TypeError):
        waste_result = {
            "waste_category": "General",
            "waste_confidence": 0.5,
            "waste_top3": [],
        }

    return {
        "object_name": primary_name,
        "confidence": round(float(primary_conf), 4),
        "domain": guide["domain"],
        "icon": guide["icon"],
        "target_bin": guide["bin"],
        "bin_color": guide["bin_color"],
        "bin_bg": guide["bin_bg"],
        "action": guide["action"],
        "fact": guide["fact"],
        "top_alternatives": top_alternatives,
        "detected_objects": extra_objects[:5],
        "waste_info": waste_result,
    }
