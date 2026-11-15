import numpy as np
import tensorflow as tf  # pyright: ignore[reportMissingModuleSource]

model = tf.keras.models.load_model("models/best_model.keras")

# predict() ke andar:
def predict(image):
    arr = np.expand_dims(np.array(image), 0)
    probs = model.predict(arr)[0]
    return {"prediction": int(probs.argmax()),
            "confidence": float(probs.max())}