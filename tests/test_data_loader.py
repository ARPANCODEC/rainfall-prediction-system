"""
Test module for data_loader
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data, get_data_summary, clean_data

# Try importing pytest, if not available, use unittest
try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False
    import unittest


class TestDataLoader:
    """Test cases for data_loader"""
    
    def test_load_data_file_not_found(self):
        """Test loading data with invalid file path"""
        try:
            load_data('invalid_path.csv')
            assert False, "Should have raised FileNotFoundError"
        except FileNotFoundError:
            assert True
    
    def test_load_data_success(self):
        """Test loading data successfully"""
        # Create a small test CSV
        test_data = pd.DataFrame({
            'Date': ['2008-01-01', '2008-01-02'],
            'Location': ['Albury', 'Albury'],
            'MinTemp': [13.4, 7.4],
            'MaxTemp': [22.9, 25.1],
            'RainTomorrow': ['No', 'No']
        })
        test_data.to_csv('test_data.csv', index=False)
        
        try:
            df = load_data('test_data.csv')
            assert df.shape == (2, 5)
            assert 'Date' in df.columns
            assert 'Location' in df.columns
        finally:
            # Clean up
            if os.path.exists('test_data.csv'):
                os.remove('test_data.csv')
    
    def test_get_data_summary(self):
        """Test data summary generation"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': ['x', 'y', 'z'],
            'C': [1.5, 2.5, 3.5]
        })
        
        summary = get_data_summary(df)
        assert summary['shape'] == (3, 3)
        assert 'A' in summary['numeric_columns']
        assert 'B' in summary['categorical_columns']
    
    def test_clean_data(self):
        """Test data cleaning"""
        df = pd.DataFrame({
            'RainTomorrow': ['Yes', 'No', 'Yes', 'No'],
            'RainToday': ['Yes', 'No', 'No', 'Yes'],
            'Temp': [10, 20, 30, 40]
        })
        
        df_clean = clean_data(df)
        assert df_clean['RainTomorrow'].dtype == int
        assert df_clean['RainToday'].dtype == int
        assert df_clean.shape[0] == 4
        
        # Check values
        assert df_clean['RainTomorrow'].iloc[0] == 1
        assert df_clean['RainTomorrow'].iloc[1] == 0
        assert df_clean['RainToday'].iloc[0] == 1
        assert df_clean['RainToday'].iloc[1] == 0


# If pytest is available, run with pytest
if HAS_PYTEST:
    def run_tests():
        """Run tests using pytest"""
        pytest.main([__file__, "-v"])
    
    if __name__ == '__main__':
        run_tests()
else:
    if __name__ == '__main__':
        unittest.main()