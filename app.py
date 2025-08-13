# Standard imports
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import os
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

plt.style.use('ggplot')

# ------------------------------
# Load dataset
# ------------------------------
@st.cache_data
def load_data(path='data/Titanic_train.csv'):
    df = pd.read_csv(path)
    return df

# ------------------------------
# Preprocess dataset
# ------------------------------
def preprocess_data(df):
    df = df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'])
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    num_imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    if 'Embarked' in df.columns:
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
        df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    return df

# ------------------------------
# Train models
# ------------------------------
def train_models(X_train, y_train):
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42)
    }
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
    return trained_models

# ------------------------------
# Evaluate models
# ------------------------------
def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
    return results

# ------------------------------
# Save model
# ------------------------------
def save_model(model, path='model.pkl'):
    with open(path, 'wb') as f:
        pickle.dump(model, f)

# ------------------------------
# Main App
# ------------------------------
def main():
    st.set_page_config(page_title="Titanic Survival Prediction", layout="wide")
    st.title("🚢 Titanic Survival Prediction App")
    st.write("""
        This app allows you to explore the Titanic dataset, visualize data, 
        train models, and make survival predictions in real-time!
    """)

    # Sidebar Navigation
    menu = ["Home", "Data Exploration", "Visualizations", "Model Prediction", "Model Performance"]
    choice = st.sidebar.selectbox("Navigation", menu)

    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X = df_processed.drop('Survived', axis=1)
    y = df_processed['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = models[best_model_name]

    # ------------------------------
    # Home
    # ------------------------------
    if choice == "Home":
        st.subheader("Welcome!")
        st.write("Use the sidebar to navigate through the app features.")

    # ------------------------------
    # Data Exploration
    # ------------------------------
    elif choice == "Data Exploration":
        st.subheader("Data Exploration")
        st.write("### Dataset Overview")
        st.write(f"Shape: {df.shape}")
        st.write("Columns:", df.columns.tolist())
        st.write(df.dtypes)

        st.write("### Sample Data")
        st.dataframe(df.head())

        st.write("### Interactive Filtering")
        sex_filter = st.multiselect("Select Sex", options=df['Sex'].unique(), default=df['Sex'].unique())
        pclass_filter = st.multiselect("Select Pclass", options=df['Pclass'].unique(), default=df['Pclass'].unique())
        filtered_data = df[df['Sex'].isin(sex_filter) & df['Pclass'].isin(pclass_filter)]
        st.dataframe(filtered_data)

    # ------------------------------
    # Visualizations
    # ------------------------------
    elif choice == "Visualizations":
        st.subheader("Visualizations")

        col1, col2 = st.columns(2)

        with col1:
            st.write("### Survival Count")
            fig1, ax1 = plt.subplots()
            sns.countplot(x='Survived', data=df, ax=ax1)
            st.pyplot(fig1)

            st.write("### Pclass vs Survival")
            fig3, ax3 = plt.subplots()
            sns.countplot(x='Pclass', hue='Survived', data=df, ax=ax3)
            st.pyplot(fig3)

        with col2:
            st.write("### Age Distribution by Survival")
            fig2, ax2 = plt.subplots()
            sns.histplot(data=df, x='Age', hue='Survived', kde=True, ax=ax2)
            st.pyplot(fig2)

    # ------------------------------
    # Model Prediction
    # ------------------------------
    elif choice == "Model Prediction":
        st.subheader("Predict Survival")
        st.write("Enter passenger details:")

        # User input widgets
        pclass = st.selectbox("Pclass", [1, 2, 3])
        sex = st.radio("Sex", ["male", "female"])
        age = st.slider("Age", 0, 80, 30)
        sibsp = st.number_input("SibSp", min_value=0, max_value=10, value=0)
        parch = st.number_input("Parch", min_value=0, max_value=10, value=0)
        fare = st.number_input("Fare", min_value=0.0, max_value=500.0, value=32.0)

        family_size = sibsp + parch + 1
        is_alone = 1 if family_size == 1 else 0
        sex_num = 0 if sex == "male" else 1

        input_df = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex_num],
            'Age': [age],
            'SibSp': [sibsp],
            'Parch': [parch],
            'Fare': [fare],
            'FamilySize': [family_size],
            'IsAlone': [is_alone]
        })

        if st.button("Predict"):
            prediction = best_model.predict(input_df)[0]
            prediction_proba = best_model.predict_proba(input_df)[0][prediction]
            st.write(f"**Predicted Survival:** {'Yes' if prediction==1 else 'No'}")
            st.write(f"**Prediction Confidence:** {prediction_proba:.2f}")

    # ------------------------------
    # Model Performance
    # ------------------------------
    elif choice == "Model Performance":
        st.subheader("Model Evaluation")
        for name, metrics in results.items():
            st.write(f"### {name}")
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            st.metric("Precision", f"{metrics['precision']:.4f}")
            st.metric("Recall", f"{metrics['recall']:.4f}")
            st.metric("F1 Score", f"{metrics['f1']:.4f}")

            st.write("Confusion Matrix:")
            st.write(metrics['confusion_matrix'])

        st.write(f"✅ Best Model: {best_model_name} (Accuracy: {results[best_model_name]['accuracy']:.4f})")

if __name__ == '__main__':
    main()
