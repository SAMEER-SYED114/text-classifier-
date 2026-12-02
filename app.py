import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
stop = set(stopwords.words("english"))

tv = joblib.load("tfidf.pkl")
model = joblib.load("model.pkl")

def preprocess(text):
    text = re.sub(r"[^a-z\s]", "", text.lower())
    words = [w for w in text.split() if w not in stop]
    return " ".join(words)

st.title("Text Classifier")
user_text = st.text_area("Enter text")

if st.button("Predict"):
    vec = tv.transform([preprocess(user_text)])
    st.write("Prediction:", model.predict(vec)[0])