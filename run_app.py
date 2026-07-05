#!/usr/bin/env python
"""
Entry point for the Rainfall Prediction Application
Run: python run_app.py
"""

import subprocess
import sys
import os

def main():
    # Check if streamlit is installed
    try:
        import streamlit
    except ImportError:
        print("Streamlit not found. Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # Run the app
    app_path = os.path.join(os.path.dirname(__file__), "app", "main.py")
    subprocess.run(["streamlit", "run", app_path])

if __name__ == "__main__":
    main()