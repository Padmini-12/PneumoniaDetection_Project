import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# -----------------------------
# Load trained model
# -----------------------------
MODEL_PATH = "pneumonia_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Image size used during training
IMG_SIZE = (224, 224)

# -----------------------------
# Prediction Function
# -----------------------------
def predict_pneumonia(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array)[0][0]

    # Decision threshold
    if prediction > 0.5:
        label = "PNEUMONIA"
        confidence = prediction * 100
    else:
        label = "NORMAL"
        confidence = (1 - prediction) * 100

    return label, round(confidence, 2)