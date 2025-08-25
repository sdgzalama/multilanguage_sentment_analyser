# app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
import re
import string

# -----------------------------
# Streamlit App Interface
# -----------------------------
st.set_page_config(
    page_title="Tanzania Multilingual Sentiment Analysis",
    page_icon="🌍",
    layout="wide"
)

st.title("Hamasa Media Group Multilingual Sentiment & Project Analysis")
st.write("""
Analyze text data in **English or Swahili** for **sentiment** and automatically classify each text 
into **Food Policy** or **Human Rights** projects in Tanzania.
Using Hugging Face model: `nlptown/bert-base-multilingual-uncased-sentiment`.
""")

# -----------------------------
# Load Hugging Face Model
# -----------------------------
@st.cache_resource
def load_model():
    model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
    sentiment_pipeline = pipeline("sentiment-analysis", model=model_name)
    return sentiment_pipeline

model = load_model()

# -----------------------------
# Text Preprocessing (Multilingual)
# -----------------------------
def preprocess_text(text):
    """Clean text for multilingual analysis"""
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    text = text.strip()
    return text

# -----------------------------
# Project Classification (Multilingual)
# -----------------------------
def classify_project(text):
    text_lower = text.lower()

    # English + Swahili keywords for Food Policy
    food_keywords = ["food", "agriculture", "farm", "policy", "industry", "crop", "market", "distribution", "subsidy",
                     "chakula", "kilimo", "shamba", "sera", "viwanda", "mazao", "soko", "usambazaji", "fadhila"]

    # English + Swahili keywords for Human Rights
    human_rights_keywords = ["rights", "protest", "freedom", "law", "gender", "child", "labor", "human rights", "civil",
                             "haki", "protesti", "uhuru", "sheria", "jamii", "watoto", "ajira", "binadamu"]

    if any(word in text_lower for word in food_keywords):
        return "Food Policy"
    elif any(word in text_lower for word in human_rights_keywords):
        return "Human Rights"
    else:
        return "Unclassified"

# -----------------------------
# Input Options
# -----------------------------
input_option = st.radio("Select input type:", ("Upload File", "Paste Text"))

# -----------------------------
# Analyze Uploaded File
# -----------------------------
if input_option == "Upload File":
    uploaded_file = st.file_uploader("Upload your CSV or Excel file", type=["csv", "xlsx"])
    if uploaded_file:
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
        except ImportError:
            st.error("Missing dependency to read Excel files. Run `pip install openpyxl`.")
            st.stop()

        st.subheader("📄 Data Preview")
        st.dataframe(df.head())

        text_column = st.selectbox("Select the column containing text", df.columns)

        if st.button("Analyze Sentiment & Project Classification"):
            with st.spinner("Analyzing..."):
                def get_sentiment_and_project(text):
                    text_clean = preprocess_text(text)
                    try:
                        sentiment_result = model(text_clean)[0]
                        project_result = classify_project(text_clean)
                        return pd.Series([sentiment_result["label"], sentiment_result["score"], project_result])
                    except Exception:
                        return pd.Series(["ERROR", 0.0, "Unclassified"])

                df[["Sentiment", "Confidence", "Project"]] = df[text_column].apply(get_sentiment_and_project)

            st.success("✅ Analysis complete!")
            st.subheader("📊 Results Preview")
            st.dataframe(df.head())

            # Visualization by project
            st.subheader("📈 Sentiment Distribution by Project")
            for project in df["Project"].unique():
                st.write(f"**{project}**")
                fig, ax = plt.subplots(figsize=(6, 4))
                df[df["Project"] == project]["Sentiment"].value_counts().plot(kind='bar', color=['green','red','orange'], ax=ax)
                ax.set_ylabel("Count")
                ax.set_xlabel("Sentiment")
                ax.set_title(f"Sentiment Distribution - {project}")
                st.pyplot(fig)

            # Download results
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv,
                file_name="project_sentiment_results.csv",
                mime="text/csv"
            )

# -----------------------------
# Analyze Pasted Text
# -----------------------------
elif input_option == "Paste Text":
    st.subheader("✏️ Enter your text (one per line or paragraph)")
    user_text = st.text_area("Paste text here:")

    if st.button("Analyze Pasted Text") and user_text.strip():
        texts = [line.strip() for line in user_text.split("\n") if line.strip()]
        df = pd.DataFrame({"Text": texts})

        with st.spinner("Analyzing..."):
            def get_sentiment_and_project(text):
                text_clean = preprocess_text(text)
                try:
                    sentiment_result = model(text_clean)[0]
                    project_result = classify_project(text_clean)
                    return pd.Series([sentiment_result["label"], sentiment_result["score"], project_result])
                except Exception:
                    return pd.Series(["ERROR", 0.0, "Unclassified"])

            df[["Sentiment", "Confidence", "Project"]] = df["Text"].apply(get_sentiment_and_project)

        st.success("✅ Analysis complete!")
        st.subheader("📊 Results Preview")
        st.dataframe(df)

        # Visualization by project
        st.subheader("📈 Sentiment Distribution by Project")
        for project in df["Project"].unique():
            st.write(f"**{project}**")
            fig, ax = plt.subplots(figsize=(6, 4))
            df[df["Project"] == project]["Sentiment"].value_counts().plot(kind='bar', color=['green','red','orange'], ax=ax)
            ax.set_ylabel("Count")
            ax.set_xlabel("Sentiment")
            ax.set_title(f"Sentiment Distribution - {project}")
            st.pyplot(fig)

        # Download CSV
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name="project_sentiment_results.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("Developed by Sidaga ❤️ using Streamlit and Hugging Face Transformers")
