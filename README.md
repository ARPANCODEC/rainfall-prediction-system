# 🌧️ Rainfall Prediction System

## Overview
A machine learning application that predicts whether it will rain tomorrow based on today's weather conditions.

## Features
- 🔮 Real-time rainfall prediction
- 📊 Interactive data visualization
- 🎯 Multiple ML models comparison
- 📈 Performance metrics dashboard
- 💡 User-friendly interface

## Installation


# Clone the repository
git clone <repository-url>
cd rainfall_prediction_project

# Install dependencies
pip install -r requirements.txt

# Run the application
python run_app.py
Open browser
http://localhost:8501 

📁 Project Structure

rainfall_prediction_project/
├── app/              # Streamlit application
├── src/              # Source code
├── tests/            # Unit tests
├── data/             # Dataset and models
├── train_model.py    # Training script
├── run_app.py        # App launcher
└── requirements.txt  # Dependencies

🛠️ Technologies
Python 3.8+

Streamlit

Scikit-learn

Pandas & NumPy

Matplotlib & Seaborn

📊 Dataset
Source: Australian weather data (2007-2017)

145,460 records

45 locations

22 weather features

📈 Results
Model	Accuracy	F1 Score	ROC AUC
Random Forest	84.2%	0.556	0.853
Logistic Regression	83.6%	0.549	0.841
Decision Tree	83.3%	0.548	0.830