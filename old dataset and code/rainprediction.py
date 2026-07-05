import fitz  # PyMuPDF
import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, jaccard_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# Load PDF and extract text
pdf_path = "DATASET.pdf"

if not os.path.exists(pdf_path):
    print(f"File not found: {pdf_path}")
else:
    pdf_document = fitz.open(pdf_path)
    text = ""
    for page_num in range(len(pdf_document)):
        page = pdf_document.load_page(page_num)
        text += page.get_text()

    # Extract data using regex
    pattern = re.compile(r"(\d+\.\d+)\s+(\d+)\s+(\w+)\s+(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+\.\d+)\s+(\d+:\d+)\s+(\d+)\s+(\w+)\s+(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\w+)\s+(\d+)")
    matches = pattern.findall(text)

    # Create DataFrame
    columns = ["MSLP_3pm", "Wind_3pm", "Dirn_3pm", "RH_3pm", "Temp_3pm",
               "MSLP_9am", "Wind_9am", "Dirn_9am", "Cld_9am", "RH_9am", "Temp_9am",
               "Time_Max_Wind", "Spd_Max_Wind", "Dirn_Max_Wind", "Sun_Hours", "Evap_mm", "Rain_mm",
               "Day", "Date"]
    df = pd.DataFrame(matches, columns=columns)

    # Convert numeric columns to appropriate type
    numeric_columns = ["MSLP_3pm", "Wind_3pm", "RH_3pm", "Temp_3pm", "MSLP_9am", "Wind_9am", "RH_9am", "Temp_9am",
                       "Cld_9am", "Spd_Max_Wind", "Sun_Hours", "Evap_mm", "Rain_mm"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors='coerce')

    # Binary classification for rain
    df["Rain"] = df["Rain_mm"].apply(lambda x: 1 if x > 0 else 0)

    # Define features and target
    X = df.drop(columns=["Date", "Rain_mm", "Rain", "Time_Max_Wind", "Day"])
    y = df["Rain"]

    # Preprocessing
    numeric_features = ["MSLP_3pm", "Wind_3pm", "RH_3pm", "Temp_3pm", "MSLP_9am", "Wind_9am", "RH_9am", "Temp_9am",
                        "Cld_9am", "Spd_Max_Wind", "Sun_Hours", "Evap_mm"]
    categorical_features = ["Dirn_3pm", "Dirn_9am", "Dirn_Max_Wind"]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Transform features before resampling
    X_transformed = preprocessor.fit_transform(X)

    # Apply SMOTE to handle imbalanced classes
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_transformed, y)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "LinearRegression": LinearRegression(),
        "KNN": KNeighborsClassifier(),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(kernel='linear', probability=True, random_state=42)
    }

    results = []

    for name, model in models.items():
        clf = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        if hasattr(clf.named_steps['classifier'], 'predict_proba'):
            y_pred_proba = clf.predict_proba(X_test)
            if y_pred_proba.shape[1] == 2:
                y_pred_proba = y_pred_proba[:, 1]
            else:
                y_pred_proba = y_pred_proba[:, 0]
        elif hasattr(clf.named_steps['classifier'], 'decision_function'):
            y_pred_proba = clf.decision_function(X_test)
        else:
            y_pred_proba = None

        accuracy = accuracy_score(y_test, y_pred)
        jaccard = jaccard_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        logloss = log_loss(y_test, y_pred_proba) if y_pred_proba is not None and len(np.unique(y_test)) > 1 else None

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Jaccard Index": jaccard,
            "F1-Score": f1,
            "Log Loss": logloss,
            "Mean Absolute Error": mae,
            "Mean Squared Error": mse,
            "R2-Score": r2
        })

    results_df = pd.DataFrame(results)
    print("\nModel Evaluation Results:")
    print(results_df)
