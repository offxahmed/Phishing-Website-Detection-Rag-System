import streamlit as st
import pandas as pd
import numpy as np
from src.utils import load_data
from src.eda import show_eda
from src.model import train_model, load_model, predict_phishing

# Set page config
st.set_page_config(page_title="Phishing Website Detection", layout="wide")

# Custom CSS for Dark Theme and Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
    }
    h1, h2, h3 {
        color: #ff4b4b;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.title("Phishing Website Detection System")
    st.write("IDS Semester Project - Fall 2024")

    # Load Data
    DATA_PATH = "dataset.csv"
    df = load_data(DATA_PATH)

    if df is None:
        st.error("Dataset not found. Please ensure 'dataset.csv' is in the project directory.")
        return

    # Sidebar Navigation
    st.sidebar.title("Navigation")
    options = st.sidebar.radio("Go to", ["Introduction", "EDA", "Model Training & Evaluation", "Prediction"])

    if options == "Introduction":
        st.header("Project Introduction")
        st.write("""
        ### Objective
        The goal of this project is to detect phishing websites using Machine Learning.
        We analyze various features of a URL and website content to classify it as **Legitimate** or **Phishing**.

        ### Dataset
        The dataset contains features like URL length, presence of IP address, SSL state, etc.
        
        ### Tools Used
        - **Python**: Core programming language.
        - **Pandas**: Data manipulation.
        - **Seaborn/Matplotlib**: Data visualization.
        - **Scikit-Learn**: Machine Learning (Random Forest).
        - **Streamlit**: Web Application.
        """)
        st.image("https://www.cybersecurity-insiders.com/wp-content/uploads/2019/11/Phishing-1.jpg", caption="Phishing Detection", use_column_width=True)

    elif options == "EDA":
        show_eda(df)

    elif options == "Model Training & Evaluation":
        st.header("Model Training & Evaluation")
        
        if st.button("Train Model"):
            with st.spinner("Training Random Forest Classifier..."):
                accuracy, report, cm, model = train_model(df)
            
            st.success(f"Model Trained Successfully! Accuracy: {accuracy:.4f}")
            
            st.subheader("Classification Report")
            st.json(report)
            
            st.subheader("Confusion Matrix")
            st.write(cm)
        else:
            st.info("Click the button above to train the model.")

    elif options == "Prediction":
        st.header("Real-time Prediction")
        
        model = load_model()
        
        if model is None:
            st.warning("Model not found. Please train the model first in the 'Model Training' section.")
        else:
            st.write("Enter feature values to predict:")
            
            # Dynamic input fields based on dataset columns (excluding Result and index)
            # For simplicity in this demo, we'll take a few key features or all if feasible.
            # The dataset has 30+ features. Creating 30 sliders is overwhelming but required for accurate prediction.
            # We will create a form.
            
            if 'index' in df.columns:
                feature_cols = df.drop(['index', 'Result'], axis=1).columns
            else:
                feature_cols = df.drop(['Result'], axis=1).columns
                
            input_data = {}
            
            with st.form("prediction_form"):
                cols = st.columns(3)
                for i, col in enumerate(feature_cols):
                    # Assuming features are -1, 0, 1 or similar small integers
                    # We check unique values to decide input type
                    unique_vals = sorted(df[col].unique())
                    if len(unique_vals) < 10:
                        input_data[col] = cols[i % 3].selectbox(f"{col}", unique_vals)
                    else:
                        input_data[col] = cols[i % 3].number_input(f"{col}", value=float(df[col].mean()))
                
                submitted = st.form_submit_button("Predict")
                
            if submitted:
                # Convert input_data to list in correct order
                input_list = [input_data[col] for col in feature_cols]
                prediction = predict_phishing(model, input_list)
                
                if prediction == 1:
                    st.error("Prediction: PHISHING WEBSITE")
                else:
                    st.success("Prediction: LEGITIMATE WEBSITE")

if __name__ == "__main__":
    main()
