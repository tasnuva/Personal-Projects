import streamlit as st
import pandas as pd
from analysis import analyze_product

# StreamLit is used for a better demonstration and visualization of the process in action


# Loading Data

DATA_PATH = "data/processed/processed_reviews.csv"
df = pd.read_csv(DATA_PATH)

# Get unique product IDs
product_ids = df["product_id"].dropna().unique()



# UI Layout

st.set_page_config(page_title="Churn Analysis Chatbot", layout="wide")

st.title("📊 Customer Churn Analysis Chatbot")
st.markdown("Analyze customer dissatisfaction using AI-powered insights.")



# Product Selection

st.subheader("🔍 Select Product")

selected_product = st.selectbox(
    "Choose a Product ID",
    product_ids
)



# Question Selection

st.subheader("💬 Ask a Question")

preset_questions = [
    "What are the main reasons customers are dissatisfied?",
    "What are the most common complaints?",
    "Why are customers returning this product?",
    "What improvements should be made?"
]

selected_question = st.selectbox(
    "Choose a question",
    preset_questions
)

custom_question = st.text_input("Or type your own question")

question = custom_question if custom_question else selected_question



# Analyze Button

if st.button("🚀 Analyze"):

    with st.spinner("Analyzing reviews..."):

        result = analyze_product(
            DATA_PATH,
            selected_product,
            question
        )

    st.subheader("📈 Analysis Result")
    st.write(result)


# View high-risk reviews
with st.expander("⚠️ View High-Risk Reviews (LSTM Filtered)"):
    high_risk_reviews = get_high_risk_reviews(df, selected_product)

    if high_risk_reviews:
        for r in high_risk_reviews:
            st.write(f"- {r}")
    else:
        st.write("No high-risk reviews found for this product.")