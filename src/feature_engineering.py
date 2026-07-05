import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Perform feature engineering on the dataset
    """
    df_copy = df.copy()
    
    # Create derived features
    df_copy['TempRange'] = df_copy['MaxTemp'] - df_copy['MinTemp']
    df_copy['HumidityDiff'] = df_copy['Humidity9am'] - df_copy['Humidity3pm']
    df_copy['PressureDiff'] = df_copy['Pressure9am'] - df_copy['Pressure3pm']
    df_copy['WindSpeedDiff'] = df_copy['WindSpeed9am'] - df_copy['WindSpeed3pm']
    df_copy['HumidityAvg'] = (df_copy['Humidity9am'] + df_copy['Humidity3pm']) / 2
    df_copy['PressureAvg'] = (df_copy['Pressure9am'] + df_copy['Pressure3pm']) / 2
    df_copy['TempAvg'] = (df_copy['Temp9am'] + df_copy['Temp3pm']) / 2
    
    # Temporal features (if Date exists)
    if 'Date' in df_copy.columns:
        df_copy['Date'] = pd.to_datetime(df_copy['Date'])
        df_copy['Month'] = df_copy['Date'].dt.month
        df_copy['Day'] = df_copy['Date'].dt.day
        df_copy['Year'] = df_copy['Date'].dt.year
        df_copy['DayOfYear'] = df_copy['Date'].dt.dayofyear
        df_copy['Weekend'] = df_copy['Date'].dt.dayofweek.isin([5, 6]).astype(int)
        
        # Season
        df_copy['Season'] = df_copy['Month'].map({
            12: 'Summer', 1: 'Summer', 2: 'Summer',
            3: 'Autumn', 4: 'Autumn', 5: 'Autumn',
            6: 'Winter', 7: 'Winter', 8: 'Winter',
            9: 'Spring', 10: 'Spring', 11: 'Spring'
        })
    
    # Interaction features
    df_copy['Rain_Gust'] = df_copy['Rainfall'] * df_copy['WindGustSpeed']
    df_copy['Humidity_Temp'] = df_copy['Humidity9am'] * df_copy['Temp9am']
    df_copy['Pressure_Humidity'] = df_copy['Pressure9am'] * df_copy['Humidity9am']
    
    # Extreme indicators
    df_copy['High_Wind'] = (df_copy['WindGustSpeed'] > 50).astype(int)
    df_copy['High_Humidity'] = (df_copy['Humidity9am'] > 80).astype(int)
    df_copy['Low_Pressure'] = (df_copy['Pressure9am'] < 1000).astype(int)
    df_copy['High_Temp'] = (df_copy['MaxTemp'] > 35).astype(int)
    
    print(f"✅ Feature engineering complete! Added {len(df_copy.columns) - len(df.columns)} new features.")
    return df_copy

def get_feature_importance_names(preprocessor, feature_importances):
    """
    Get feature names with their importance values
    """
    # Get feature names from preprocessor
    numeric_features = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
                        'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
                        'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                        'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm',
                        'TempRange', 'HumidityDiff', 'PressureDiff', 'WindSpeedDiff',
                        'HumidityAvg', 'PressureAvg', 'TempAvg', 'Location_encoded']
    
    # Get categorical feature names
    cat_features = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm']
    
    # Combine all feature names
    feature_names = numeric_features + cat_features
    
    return feature_names[:len(feature_importances)]