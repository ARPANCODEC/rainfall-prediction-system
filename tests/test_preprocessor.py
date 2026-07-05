"""
Test module for WeatherPreprocessor
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessor import WeatherPreprocessor

# Try importing pytest, if not available, use unittest
try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False
    import unittest


class TestPreprocessor:
    """Test cases for WeatherPreprocessor"""
    
    def test_create_features(self):
        """Test feature creation"""
        preprocessor = WeatherPreprocessor()
        
        df = pd.DataFrame({
            'MinTemp': [10, 20],
            'MaxTemp': [25, 35],
            'Humidity9am': [60, 70],
            'Humidity3pm': [40, 50],
            'Pressure9am': [1015, 1020],
            'Pressure3pm': [1012, 1018],
            'WindSpeed9am': [10, 15],
            'WindSpeed3pm': [20, 25],
            'Temp9am': [18, 22],
            'Temp3pm': [24, 30],
            'Location': ['Albury', 'Cobar'],
            'WindGustDir': ['N', 'E'],
            'WindDir9am': ['N', 'E'],
            'WindDir3pm': ['N', 'E']
        })
        
        df_features = preprocessor.create_features(df)
        
        # Check new features were created
        assert 'TempRange' in df_features.columns
        assert 'HumidityDiff' in df_features.columns
        assert 'PressureDiff' in df_features.columns
        assert 'WindSpeedDiff' in df_features.columns
        assert 'Location_encoded' in df_features.columns
        
        # Check values
        assert df_features['TempRange'].iloc[0] == 15  # MaxTemp - MinTemp
        assert df_features['HumidityDiff'].iloc[0] == 20  # 60 - 40
        assert df_features['PressureDiff'].iloc[0] == 3   # 1015 - 1012
    
    def test_build_preprocessor(self):
        """Test preprocessor building"""
        preprocessor = WeatherPreprocessor()
        preprocessor.build_preprocessor()
        
        assert preprocessor.preprocessor is not None
        assert len(preprocessor.preprocessor.transformers) == 2
        
        # Check transformer names
        transformer_names = [name for name, _, _ in preprocessor.preprocessor.transformers]
        assert 'num' in transformer_names
        assert 'cat' in transformer_names
    
    def test_preprocessor_fit_transform(self):
        """Test fitting and transforming"""
        preprocessor = WeatherPreprocessor()
        
        # Create sample data
        df = pd.DataFrame({
            'MinTemp': [10, 20, 30],
            'MaxTemp': [25, 35, 40],
            'Humidity9am': [60, 70, 80],
            'Humidity3pm': [40, 50, 60],
            'Pressure9am': [1015, 1020, 1018],
            'Pressure3pm': [1012, 1018, 1016],
            'WindSpeed9am': [10, 15, 20],
            'WindSpeed3pm': [20, 25, 30],
            'Temp9am': [18, 22, 25],
            'Temp3pm': [24, 30, 33],
            'Location': ['Albury', 'Cobar', 'Sydney'],
            'WindGustDir': ['N', 'E', 'S'],
            'WindDir9am': ['N', 'E', 'S'],
            'WindDir3pm': ['N', 'E', 'S']
        })
        
        df_features = preprocessor.create_features(df)
        X = df_features[preprocessor.numeric_extended + preprocessor.categorical_features]
        
        X_transformed = preprocessor.fit_transform(X)
        
        assert X_transformed.shape[0] == 3
        assert X_transformed.shape[1] > 0
        
    def test_preprocessor_save_load(self):
        """Test saving and loading preprocessor"""
        preprocessor = WeatherPreprocessor()
        preprocessor.build_preprocessor()
        
        # Save
        preprocessor.save('test_preprocessor.pkl')
        assert os.path.exists('test_preprocessor.pkl')
        
        # Load
        new_preprocessor = WeatherPreprocessor()
        new_preprocessor.load('test_preprocessor.pkl')
        
        assert new_preprocessor.preprocessor is not None
        
        # Clean up
        os.remove('test_preprocessor.pkl')
    
    def test_transform_without_fit(self):
        """Test that transform raises error when not fitted"""
        preprocessor = WeatherPreprocessor()
        preprocessor.build_preprocessor()
        
        df = pd.DataFrame({
            'MinTemp': [10, 20],
            'MaxTemp': [25, 35],
            'Humidity9am': [60, 70],
            'Humidity3pm': [40, 50],
            'Pressure9am': [1015, 1020],
            'Pressure3pm': [1012, 1018],
            'WindSpeed9am': [10, 15],
            'WindSpeed3pm': [20, 25],
            'Temp9am': [18, 22],
            'Temp3pm': [24, 30],
            'Location': ['Albury', 'Cobar'],
            'WindGustDir': ['N', 'E'],
            'WindDir9am': ['N', 'E'],
            'WindDir3pm': ['N', 'E']
        })
        
        df_features = preprocessor.create_features(df)
        X = df_features[preprocessor.numeric_extended + preprocessor.categorical_features]
        
        # Should raise error when transforming without fitting
        try:
            preprocessor.transform(X)
            assert False, "Should have raised ValueError"
        except ValueError:
            assert True


# If pytest is available, run with pytest
if HAS_PYTEST:
    def run_tests():
        """Run tests using pytest"""
        pytest.main([__file__, "-v"])
    
    # Auto-run when script is executed directly
    if __name__ == '__main__':
        run_tests()
else:
    # Fallback to unittest
    if __name__ == '__main__':
        unittest.main()