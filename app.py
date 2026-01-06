import streamlit as st
st.set_page_config(page_title="End-to-End SVM", layout="wide")

import pandas as pd
import numpy as np
import os
import seaborn as sns
import requests
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ======================================================
# Logger
# ======================================================
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# ======================================================
# Session State Initialization
# ======================================================
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

if "df_model" not in st.session_state:
    st.session_state.df_model = None

# ======================================================
# Folder Setup
# ======================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

log("Application started")

# ======================================================
# Title
# ======================================================
st.title("End-to-End SVM Platform")

# ======================================================
# Sidebar – SVM Settings
# ======================================================
st.sidebar.header("SVM Settings")
kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
C = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])

# ======================================================
# Step 1: Data Ingestion
# ======================================================
st.header("Step 1: Data Ingestion")

option = st.radio("Choose Data Source", ["Download Dataset", "Upload CSV"])
df = None

if option == "Download Dataset":
    if st.button("Download Iris Dataset"):
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)

        raw_path = os.path.join(RAW_DIR, "iris.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)
        st.success("Dataset downloaded successfully")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        df = pd.read_csv(raw_path)
        st.success("File uploaded successfully")

# ======================================================
# Step 2: EDA
# ======================================================
if df is not None:
    st.header("Step 2: Exploratory Data Analysis")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing values:", df.isnull().sum())

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ======================================================
# Step 3: Data Cleaning
# ======================================================
if df is not None:
    st.header("Step 3: Data Cleaning")

    strategy = st.selectbox(
        "Missing Value Strategy", ["Mean", "Median", "Drop Rows"]
    )

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    st.session_state.df_clean = df_clean
    st.success("Data cleaning completed")

else:
    st.info("Please complete Step 1 first")

# ======================================================
# Step 4: Save Cleaned Dataset
# ======================================================
if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("No cleaned data found. Complete Step 3 first.")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cleaned_dataset_{timestamp}.csv"
        path = os.path.join(CLEAN_DIR, filename)

        st.session_state.df_clean.to_csv(path, index=False)
        st.success("Cleaned dataset saved")
        st.info(f"Saved at: {path}")

# ======================================================
# Step 5: Load Cleaned Dataset
# ======================================================
st.header("Step 5: Load Cleaned Dataset")

clean_files = os.listdir(CLEAN_DIR)

if not clean_files:
    st.warning("No cleaned datasets found")
else:
    selected = st.selectbox("Select Cleaned Dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEAN_DIR, selected))
    st.session_state.df_model = df_model

    st.success(f"Loaded: {selected}")
    st.dataframe(df_model.head())

# ======================================================
# Step 6: Train SVM (Classification Only)
# ======================================================
if st.session_state.df_model is not None:

    st.header("Step 6: Train SVM")

    df_model = st.session_state.df_model
    target = st.selectbox("Select Target Column", df_model.columns)

    # ----- Target Validation (CORRECT WAY) -----
    y_raw = df_model[target]

    if y_raw.nunique() > 20:
        st.error(
            "Selected target appears to be continuous.\n\n"
            "SVM Classifier (SVC) supports ONLY classification problems.\n"
            "Please select a categorical target column."
        )
        st.stop()

    # Encode categorical target
    y = y_raw
    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    # Features
    X = df_model.drop(columns=[target])
    X = X.select_dtypes(include=np.number)

    if X.empty:
        st.error("No numeric features available for training")
        st.stop()

    # Scaling
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Train SVM
    model = SVC(kernel=kernel, C=C, gamma=gamma)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"Accuracy: {acc:.2f}")

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

else:
    st.info("Load a cleaned dataset in Step 5 to train the model.")