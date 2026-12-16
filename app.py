import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="Spam Detector AI",
    page_icon="📧",
    layout="centered"
)

model_path = "model/spam_model.pkl"

if not os.path.exists(model_path):
    st.error("Model not found! Please run train_model.py first.")
    st.stop()

model = joblib.load(model_path)

st.title("📧 Email & SMS Spam Detector")
st.write("AI-powered message classification using Machine Learning.")
st.divider()

st.subheader("Check Your Message")

message = st.text_area(
    "Enter your message below:",
    placeholder="Type or paste your message here...",
    height=150
)

if st.button("🔍 Check Message", use_container_width=True):
    if message.strip() == "":
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        confidence = max(probabilities) * 100

        if prediction == "spam":
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")
        st.caption("This is an ML prediction, not a guarantee.")

st.divider()
st.caption("Built with Python, Scikit-learn and Streamlit.")