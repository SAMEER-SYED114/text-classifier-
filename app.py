import streamlit as st
import joblib
import re

tv = joblib.load("tfidf.pkl")
model = joblib.load("model.pkl")

labels = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

def preprocess(text):
    return re.sub(r"[^a-z\s]", "", text.lower())

st.title("Emotion Classifier")
user_text = st.text_area("Enter text")

if st.button("Predict"):
    vec = tv.transform([preprocess(user_text)])
    pred = model.predict(vec)[0]
    st.write("Prediction:", labels[pred])