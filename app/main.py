from sklearn.preprocessing import StandardScaler
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib
import pickle
import sys
import os

# Page configuration
st.set_page_config(
    page_title="Rainfall Prediction System",
    page_icon="🌧️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1E88E5;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #616161;
    }
    .prediction-box {
        background-color: #e3f2fd;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        border: 2px solid #1E88E5;
    }
    .prediction-rain {
        font-size: 3rem;
        font-weight: bold;
        color: #D32F2F;
    }
    .prediction-no-rain {
        font-size: 3rem;
        font-weight: bold;
        color: #388E3C;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/000000/rain.png", width=80)
st.sidebar.markdown("# 🌧️ Rainfall Prediction")
st.sidebar.markdown("---")

# Load model and preprocessor
@st.cache_resource
def load_model():
    try:
        model = joblib.load('data/models/best_model.pkl')
        
        # Load preprocessor properly
        with open('data/models/preprocessor.pkl', 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        # Handle both old and new format
        if isinstance(preprocessor_data, dict):
            scaler = preprocessor_data.get('scaler')
            features = preprocessor_data.get('features')
            if scaler is None:
                # Create a new scaler if not present
                scaler = StandardScaler()
                # Fit on sample data
                df = pd.read_csv('data/weatherAUS.csv')
                df = df.dropna(subset=['RainTomorrow'])
                X_sample = df[features].fillna(df[features].median())
                scaler.fit(X_sample)
        else:
            scaler = preprocessor_data
            features = ['Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                       'Temp9am', 'Temp3pm', 'WindSpeed9am', 'WindSpeed3pm',
                       'RainToday', 'Cloud9am']
        
        return model, scaler, features
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

model, scaler, features = load_model()

# Main content
st.markdown('<div class="main-header">🌧️ Rainfall Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Predict whether it will rain tomorrow based on today\'s weather conditions</div>', unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "📊 Model Performance", "📈 Visualizations", "ℹ️ About"])

with tab1:
    st.markdown("### Enter Today's Weather Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        location = st.selectbox(
            "Location",
            ['Albury', 'BadgerysCreek', 'Cobar', 'CoffsHarbour', 'Moree', 
             'Newcastle', 'NorahHead', 'NorfolkIsland', 'Penrith', 'Richmond',
             'Sydney', 'SydneyAirport', 'WaggaWagga', 'Williamtown', 'Wollongong',
             'Canberra', 'Tuggeranong', 'MountGinini', 'Ballarat', 'Bendigo',
             'Sale', 'MelbourneAirport', 'Melbourne', 'Mildura', 'Nhil',
             'Portland', 'Watsonia', 'Dartmoor', 'Brisbane', 'Cairns',
             'GoldCoast', 'Townsville', 'Adelaide', 'MountGambier', 'Nuriootpa',
             'Woomera', 'Albany', 'Perth', 'PerthAirport', 'PearceRAAF',
             'Esperance', 'Darwin', 'AliceSprings', 'Hobart', 'Launceston']
        )
        min_temp = st.number_input("Min Temperature (°C)", value=12.0, min_value=-5.0, max_value=35.0)
        max_temp = st.number_input("Max Temperature (°C)", value=25.0, min_value=-5.0, max_value=50.0)
        rainfall = st.number_input("Rainfall (mm)", value=0.0, min_value=0.0, max_value=200.0)
    
    with col2:
        evaporation = st.number_input("Evaporation (mm)", value=5.0, min_value=0.0, max_value=30.0)
        sunshine = st.number_input("Sunshine (hours)", value=8.0, min_value=0.0, max_value=12.0)
        wind_gust_dir = st.selectbox("Wind Gust Direction", ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'NNE', 'ENE', 'ESE', 'SSE', 'SSW', 'WSW', 'WNW', 'NNW'])
        wind_gust_speed = st.number_input("Wind Gust Speed (km/h)", value=30.0, min_value=0.0, max_value=150.0)
    
    with col3:
        wind_dir_9am = st.selectbox("Wind Direction 9am", ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'NNE', 'ENE', 'ESE', 'SSE', 'SSW', 'WSW', 'WNW', 'NNW'])
        wind_speed_9am = st.number_input("Wind Speed 9am (km/h)", value=15.0, min_value=0.0, max_value=100.0)
        humidity_9am = st.slider("Humidity 9am (%)", 0, 100, 70)
        pressure_9am = st.number_input("Pressure 9am (hPa)", value=1015.0, min_value=950.0, max_value=1050.0)
        temp_9am = st.number_input("Temperature 9am (°C)", value=18.0, min_value=-5.0, max_value=45.0)
        rain_today = st.selectbox("Rain Today?", ['No', 'Yes'])
    
    st.markdown("---")
    
    if st.button("🔮 Predict Rainfall", type="primary"):
        if model is None or scaler is None:
            st.error("Model not loaded. Please train the model first.")
        else:
            try:
                # Prepare input data
                input_data = pd.DataFrame({
                    'Humidity9am': [humidity_9am],
                    'Humidity3pm': [humidity_9am - 10],
                    'Pressure9am': [pressure_9am],
                    'Pressure3pm': [pressure_9am - 2],
                    'Temp9am': [temp_9am],
                    'Temp3pm': [temp_9am + 5],
                    'WindSpeed9am': [wind_speed_9am],
                    'WindSpeed3pm': [wind_speed_9am],
                    'RainToday': [1 if rain_today == 'Yes' else 0],
                    'Cloud9am': [3]
                })
                
                # Scale the input
                X_scaled = scaler.transform(input_data)
                
                # Predict
                prediction = model.predict(X_scaled)[0]
                probability = model.predict_proba(X_scaled)[0][1]
                
                # Display result
                st.markdown("---")
                st.markdown("### Prediction Result")
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    if prediction == 1:
                        st.markdown(f"""
                            <div class="prediction-box">
                                <div class="prediction-rain">🌧️ RAIN TOMORROW</div>
                                <p style="font-size: 1.2rem;">Probability: {probability*100:.1f}%</p>
                                <p style="color: #616161;">Take an umbrella with you!</p>
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                            <div class="prediction-box">
                                <div class="prediction-no-rain">☀️ NO RAIN TOMORROW</div>
                                <p style="font-size: 1.2rem;">Probability: {(1-probability)*100:.1f}%</p>
                                <p style="color: #616161;">Enjoy the weather!</p>
                            </div>
                        """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.info("Please ensure the model is properly trained.")

with tab2:
    st.markdown("### Model Performance Metrics")
    try:
        results_df = pd.read_csv('visualizations/output/model_results.csv')
        best_model = results_df.loc[results_df['F1 Score'].idxmax()]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{best_model['Accuracy']*100:.1f}%</div>
                    <div class="metric-label">Accuracy</div>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{best_model['F1 Score']:.3f}</div>
                    <div class="metric-label">F1 Score</div>
                </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{best_model['ROC AUC']:.3f}</div>
                    <div class="metric-label">ROC AUC</div>
                </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{best_model['Model']}</div>
                    <div class="metric-label">Best Model</div>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### All Models Comparison")
        st.dataframe(results_df.style.background_gradient(subset=['Accuracy', 'F1 Score', 'ROC AUC'], cmap='Blues'))
    except:
        st.warning("Model results not found. Please run the training pipeline first.")

with tab3:
    st.markdown("### Visualizations")
    viz_options = ['Confusion Matrix', 'ROC Curve', 'Feature Importance']
    selected_viz = st.selectbox("Select Visualization", viz_options)
    
    viz_paths = {
        'Confusion Matrix': 'visualizations/output/confusion_matrix.png',
        'ROC Curve': 'visualizations/output/roc_curve.png',
        'Feature Importance': 'visualizations/output/feature_importance.png'
    }
    
    try:
        from PIL import Image
        img = Image.open(viz_paths[selected_viz])
        st.image(img, caption=selected_viz, use_container_width=True)
    except:
        st.warning(f"Visualization not found. Please run the training pipeline first.")

with tab4:
    st.markdown("### About This Project")
    st.markdown("""
    #### 📋 Project Description
    This application predicts whether it will rain **tomorrow** based on **today's** weather conditions.
    
    #### 🔬 How It Works
    1. **Data Collection**: Historical weather data from Australian weather stations (2007-2017)
    2. **Feature Engineering**: Uses 10 key weather features
    3. **Model Training**: Random Forest algorithm with 50 trees
    4. **Prediction**: Real-time prediction based on input weather parameters
    
    #### 📊 Models Used
    - Random Forest 🌲
    - Logistic Regression 📈
    - Decision Tree 🌳
    
    #### 💡 How to Use
    1. Enter today's weather data
    2. Click "Predict Rainfall"
    3. Get tomorrow's rain prediction with probability
    """)
    
    try:
        df = pd.read_csv('data/weatherAUS.csv')
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Locations", df['Location'].nunique())
        with col3:
            st.metric("Date Range", f"{df['Date'].min()} to {df['Date'].max()}")
    except:
        pass

st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #9e9e9e; padding: 1rem;">
        🌧️ Rainfall Prediction System | Built with Streamlit & Scikit-learn
    </div>
""", unsafe_allow_html=True)