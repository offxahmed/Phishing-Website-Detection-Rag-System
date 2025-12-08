import pandas as pd
import streamlit as st

@st.cache_data
def load_data(filepath):
    """
    Loads the dataset from the specified filepath.
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None
