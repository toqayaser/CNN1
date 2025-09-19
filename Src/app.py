import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("models/cifar10_cnn.h5")
    return model


CLASS_NAMES = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

def preprocess_image(img):
    img = img.resize((32, 32))  
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)  
    return img

def main():
    st.title("🚀 CIFAR-10 Image Classification")
    st.write("ارفع صورة (32x32 أو أكبر) ليتم تصنيفها إلى واحدة من 10 فئات:")

    uploaded_file = st.file_uploader("📂 اختر صورة", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="📸 الصورة المدخلة", use_column_width=True)

        processed_img = preprocess_image(image)

        model = load_model()

        prediction = model.predict(processed_img)
        class_idx = np.argmax(prediction)
        class_name = CLASS_NAMES[class_idx]
        confidence = np.max(prediction) * 100


        st.success(f"✅ التوقع: **{class_name}** ({confidence:.2f}%)")

if __name__ == "__main__":
    main()
