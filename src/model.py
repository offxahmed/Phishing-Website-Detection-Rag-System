import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import streamlit as st

MODEL_PATH = "phishing_model.pkl"

def train_model(df):
    """
    Trains a Random Forest model and saves it.
    """
    if 'Result' not in df.columns:
        st.error("Target column 'Result' not found.")
        return None, None

    # Preprocessing
    # Assuming dataset is already numerical as per typical phishing datasets
    # Drop 'index' if it exists
    if 'index' in df.columns:
        df = df.drop('index', axis=1)

    X = df.drop('Result', axis=1)
    y = df['Result']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Save model
    joblib.dump(model, MODEL_PATH)
    
    return accuracy, report, cm, model

def load_model():
    """
    Loads the trained model.
    """
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except:
        return None

def predict_phishing(model, input_data):
    """
    Predicts if a website is phishing or not.
    input_data: list or array of feature values
    """
    prediction = model.predict([input_data])
    return prediction[0]
