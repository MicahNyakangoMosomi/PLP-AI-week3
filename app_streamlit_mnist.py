# app_streamlit_mnist.py
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

st.title("MNIST Classifier Demo")
st.write("Draw a digit in the canvas or upload a 28x28 grayscale image.")

# Load model (assumes you saved it as 'mnist_model.h5')
@st.cache_resource
def load_model(path="mnist_model.h5"):
    return tf.keras.models.load_model(path)

model = load_model()

# Upload or draw: for brevity we accept image uploads
uploaded = st.file_uploader("Upload a 28x28 image", type=["png","jpg","jpeg"])
if uploaded:
    img = Image.open(uploaded).convert("L").resize((28,28))
    st.image(img, caption="Input (resized)", width=150)
    arr = np.array(img).astype('float32')/255.0
    arr = np.expand_dims(arr, (0,-1))  # shape (1,28,28,1)
    pred = model.predict(arr)
    cls = np.argmax(pred, axis=1)[0]
    st.write(f"Predicted digit: **{int(cls)}**")
    st.bar_chart(pred[0])
else:
    st.info("Upload an image to get a prediction.")

#streamlit run app_streamlit_mnist.py
