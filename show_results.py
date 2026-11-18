import json

with open("models/results.json") as f:
    data = json.load(f)

print("=" * 50)
print("             MODEL COMPARISON TABLE")
print("=" * 50)
for model_name, info in data["results"].items():
    acc = info["test_accuracy"] * 100
    print(f"{model_name:<16} | Test Accuracy: {acc:.2f}%")
print("-" * 50)
print(f"Best Model       : {data['best'].upper()}")
print("=" * 50)

print("\nClasses:")
print(data["class_names"])

print("\nConfusion Matrix (MobileNetV2):")
for row in data["results"]["mobilenetv2"]["confusion_matrix"]:
    print(row)
print("=" * 50)