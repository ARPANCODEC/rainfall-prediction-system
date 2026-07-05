import pandas as pd
import numpy as np
from datetime import datetime

def validate_input(data):
    """
    Validate user input data
    """
    required_fields = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
                      'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
                      'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                      'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm']
    
    errors = []
    for field in required_fields:
        if field not in data or pd.isna(data[field]):
            errors.append(f"Missing or invalid value for {field}")
    
    return len(errors) == 0, errors

def format_prediction_result(prediction, probability, threshold=0.5):
    """
    Format prediction result for display
    """
    rain_prob = probability * 100
    no_rain_prob = (1 - probability) * 100
    
    if prediction == 1:
        status = "🌧️ RAIN TOMORROW"
        message = "Take an umbrella with you!"
        color = "red"
    else:
        status = "☀️ NO RAIN TOMORROW"
        message = "Enjoy the weather!"
        color = "green"
    
    return {
        'status': status,
        'message': message,
        'rain_probability': rain_prob,
        'no_rain_probability': no_rain_prob,
        'color': color,
        'confidence': max(rain_prob, no_rain_prob)
    }

def get_location_list():
    """
    Get list of all locations in the dataset
    """
    return [
        'Albury', 'BadgerysCreek', 'Cobar', 'CoffsHarbour', 'Moree',
        'Newcastle', 'NorahHead', 'NorfolkIsland', 'Penrith', 'Richmond',
        'Sydney', 'SydneyAirport', 'WaggaWagga', 'Williamtown', 'Wollongong',
        'Canberra', 'Tuggeranong', 'MountGinini', 'Ballarat', 'Bendigo',
        'Sale', 'MelbourneAirport', 'Melbourne', 'Mildura', 'Nhil',
        'Portland', 'Watsonia', 'Dartmoor', 'Brisbane', 'Cairns',
        'GoldCoast', 'Townsville', 'Adelaide', 'MountGambier', 'Nuriootpa',
        'Woomera', 'Albany', 'Perth', 'PerthAirport', 'PearceRAAF',
        'Esperance', 'Darwin', 'AliceSprings', 'Hobart', 'Launceston'
    ]

def get_wind_directions():
    """
    Get list of wind directions
    """
    return ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 
            'NNE', 'ENE', 'ESE', 'SSE', 'SSW', 'WSW', 'WNW', 'NNW']

def calculate_derived_features(row):
    """
    Calculate derived features from input data
    """
    features = {}
    features['TempRange'] = row.get('MaxTemp', 0) - row.get('MinTemp', 0)
    features['HumidityDiff'] = row.get('Humidity9am', 0) - row.get('Humidity3pm', 0)
    features['PressureDiff'] = row.get('Pressure9am', 0) - row.get('Pressure3pm', 0)
    features['WindSpeedDiff'] = row.get('WindSpeed9am', 0) - row.get('WindSpeed3pm', 0)
    features['HumidityAvg'] = (row.get('Humidity9am', 0) + row.get('Humidity3pm', 0)) / 2
    features['PressureAvg'] = (row.get('Pressure9am', 0) + row.get('Pressure3pm', 0)) / 2
    features['TempAvg'] = (row.get('Temp9am', 0) + row.get('Temp3pm', 0)) / 2
    return features