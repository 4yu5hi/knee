import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("knee_model.h5")

st.title("AI Knee Risk Analyzer")

uploaded_file = st.file_uploader("Upload a knee image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0][0]

    if pred < 0.5:
        label = "Normal"
        confidence = (1 - pred)
    else:
        label = "Abnormal"
        confidence = pred

    if confidence < 0.6:
        risk = "Low"
    elif confidence < 0.8:
        risk = "Medium"
    else:
        risk = "High"

    st.write(f"### Result: {label}")
    st.write(f"Confidence: {confidence*100:.2f}%")
    st.write(f"Risk Level: {risk}")
