import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def show_eda(df):
    """
    Displays Exploratory Data Analysis (EDA) in the Streamlit app.
    """
    st.header("Exploratory Data Analysis (EDA)")

    if df is None:
        st.error("No data to display.")
        return

    # 1. Dataset Overview
    st.subheader("1. Dataset Overview")
    st.write("First 5 rows of the dataset:")
    st.dataframe(df.head())
    
    st.write("Dataset Shape:")
    st.write(df.shape)
    
    st.write("Column Data Types:")
    st.write(df.dtypes)

    # 2. Summary Statistics
    st.subheader("2. Summary Statistics")
    st.write(df.describe())

    # 3. Target Distribution
    st.subheader("3. Target Distribution (Result)")
    if 'Result' in df.columns:
        fig, ax = plt.subplots()
        sns.countplot(x='Result', data=df, ax=ax)
        st.pyplot(fig)
        st.write("Result: 1 (Phishing), -1 (Legitimate) [Check dataset specifics]")
    else:
        st.warning("Column 'Result' not found for target distribution.")

    # 4. Correlation Heatmap
    st.subheader("4. Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.heatmap(df.corr(), annot=False, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

    # 5. Missing Values
    st.subheader("5. Missing Value Analysis")
    missing_values = df.isnull().sum()
    st.write(missing_values[missing_values > 0])
    if missing_values.sum() == 0:
        st.write("No missing values found.")

    # 6. Unique Values
    st.subheader("6. Unique Value Counts")
    st.write(df.nunique())

    # 7-15. Feature Distributions (Selected Features)
    st.subheader("7. Feature Distributions")
    
    # Select a few interesting features to plot
    features_to_plot = df.columns[:6] # Plot first 6 features as example
    
    for i, feature in enumerate(features_to_plot):
        if feature != 'Result':
            st.write(f"**Distribution of {feature}**")
            fig, ax = plt.subplots()
            sns.histplot(df[feature], kde=False, ax=ax)
            st.pyplot(fig)

    st.success("EDA Completed.")
