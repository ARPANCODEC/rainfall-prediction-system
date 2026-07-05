import pandas as pd
import os
import numpy as np

def load_data(filepath='data/weatherAUS.csv'):
    """
    Load the weather dataset
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found at {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"✅ Data loaded successfully! Shape: {df.shape}")
    return df

def get_data_summary(df):
    """
    Get summary statistics of the dataset
    """
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
    }
    
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        summary['date_range'] = (df['Date'].min(), df['Date'].max())
    
    return summary

def clean_data(df):
    """
    Clean the dataset
    """
    df_clean = df.copy()
    
    # Drop rows where RainTomorrow is missing
    df_clean = df_clean.dropna(subset=['RainTomorrow'])
    
    # Convert target to binary
    df_clean['RainTomorrow'] = df_clean['RainTomorrow'].map({'Yes': 1, 'No': 0})
    df_clean['RainToday'] = df_clean['RainToday'].map({'Yes': 1, 'No': 0})
    
    return df_clean

def get_feature_columns():
    """
    Get list of feature columns
    """
    numeric_features = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
                        'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
                        'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                        'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm']
    
    categorical_features = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm']
    
    return numeric_features, categorical_features