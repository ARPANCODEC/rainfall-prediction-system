import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

class WeatherPreprocessor:
    def __init__(self):
        self.numeric_features = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 
                                  'Sunshine', 'WindGustSpeed', 'WindSpeed9am', 
                                  'WindSpeed3pm', 'Humidity9am', 'Humidity3pm',
                                  'Pressure9am', 'Pressure3pm', 'Cloud9am', 
                                  'Cloud3pm', 'Temp9am', 'Temp3pm']
        
        self.categorical_features = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm']
        self.numeric_extended = self.numeric_features + ['TempRange', 'HumidityDiff',
                                                         'PressureDiff', 'WindSpeedDiff',
                                                         'HumidityAvg', 'PressureAvg',
                                                         'TempAvg', 'Location_encoded']
        self.preprocessor = None
        
    def create_features(self, df):
        """Create derived features"""
        df_copy = df.copy()
        
        # Create new features
        df_copy['TempRange'] = df_copy['MaxTemp'] - df_copy['MinTemp']
        df_copy['HumidityDiff'] = df_copy['Humidity9am'] - df_copy['Humidity3pm']
        df_copy['PressureDiff'] = df_copy['Pressure9am'] - df_copy['Pressure3pm']
        df_copy['WindSpeedDiff'] = df_copy['WindSpeed9am'] - df_copy['WindSpeed3pm']
        df_copy['HumidityAvg'] = (df_copy['Humidity9am'] + df_copy['Humidity3pm']) / 2
        df_copy['PressureAvg'] = (df_copy['Pressure9am'] + df_copy['Pressure3pm']) / 2
        df_copy['TempAvg'] = (df_copy['Temp9am'] + df_copy['Temp3pm']) / 2
        
        # Encode Location
        le = LabelEncoder()
        df_copy['Location_encoded'] = le.fit_transform(df_copy['Location'].astype(str))
        
        return df_copy
    
    def build_preprocessor(self):
        """Build the preprocessing pipeline"""
        # Numeric transformer
        numeric_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical transformer
        categorical_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer([
            ('num', numeric_transformer, self.numeric_extended),
            ('cat', categorical_transformer, self.categorical_features)
        ])
        
        return self.preprocessor
    
    def fit_transform(self, X, y=None):
        """Fit and transform the data"""
        if self.preprocessor is None:
            self.build_preprocessor()
        return self.preprocessor.fit_transform(X, y)
    
    def transform(self, X):
        """Transform the data"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        return self.preprocessor.transform(X)
    
    def save(self, filepath='data/models/preprocessor.pkl'):
        """Save the preprocessor"""
        joblib.dump(self.preprocessor, filepath)
    
    def load(self, filepath='data/models/preprocessor.pkl'):
        """Load the preprocessor"""
        self.preprocessor = joblib.load(filepath)