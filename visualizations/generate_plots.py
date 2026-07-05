import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

def plot_feature_distributions(df, save_dir='visualizations/output/'):
    """Plot feature distributions"""
    os.makedirs(save_dir, exist_ok=True)
    
    numeric_cols = ['MinTemp', 'MaxTemp', 'Rainfall', 'Humidity9am', 'Pressure9am', 'WindSpeed9am']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        if col in df.columns:
            df[col].hist(bins=30, ax=axes[i], color='skyblue', edgecolor='black')
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/feature_distributions.png', dpi=150)
    plt.close()
    print(f"✅ Feature distributions saved to {save_dir}/feature_distributions.png")

def plot_correlation_matrix(df, save_dir='visualizations/output/'):
    """Plot correlation matrix"""
    os.makedirs(save_dir, exist_ok=True)
    
    numeric_cols = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
                    'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
                    'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm']
    
    # Filter to columns that exist
    available_cols = [col for col in numeric_cols if col in df.columns]
    corr_matrix = df[available_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', 
                linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Correlation Matrix of Weather Features', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/correlation_matrix.png', dpi=150)
    plt.close()
    print(f"✅ Correlation matrix saved to {save_dir}/correlation_matrix.png")

def plot_rain_distribution(df, save_dir='visualizations/output/'):
    """Plot rain distribution"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # RainTomorrow distribution
    if 'RainTomorrow' in df.columns:
        rain_counts = df['RainTomorrow'].value_counts()
        axes[0].pie(rain_counts.values, labels=['No Rain', 'Rain'], 
                    autopct='%1.1f%%', colors=['#90CAF9', '#EF5350'], 
                    startangle=90)
        axes[0].set_title('Rain Tomorrow Distribution')
    
    # Rainfall amount distribution (log scale)
    if 'Rainfall' in df.columns:
        rainfall_data = df[df['Rainfall'] > 0]['Rainfall']
        axes[1].hist(rainfall_data, bins=50, color='skyblue', edgecolor='black')
        axes[1].set_xscale('log')
        axes[1].set_title('Rainfall Amount Distribution (log scale)')
        axes[1].set_xlabel('Rainfall (mm)')
        axes[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/rain_distribution.png', dpi=150)
    plt.close()
    print(f"✅ Rain distribution saved to {save_dir}/rain_distribution.png")

def plot_seasonal_rain(df, save_dir='visualizations/output/'):
    """Plot seasonal rain patterns"""
    os.makedirs(save_dir, exist_ok=True)
    
    if 'Month' not in df.columns:
        return
    
    monthly_rain = df.groupby('Month')['Rainfall'].mean()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    monthly_rain.plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    ax.set_title('Average Monthly Rainfall')
    ax.set_xlabel('Month')
    ax.set_ylabel('Average Rainfall (mm)')
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.tight_layout()
    plt.savefig(f'{save_dir}/seasonal_rain.png', dpi=150)
    plt.close()
    print(f"✅ Seasonal rain patterns saved to {save_dir}/seasonal_rain.png")

def plot_model_comparison(results_df, save_dir='visualizations/output/'):
    """Plot model comparison"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'F1 Score', 'ROC AUC']
    x = np.arange(len(results_df))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i*width, results_df[metric], width, label=metric)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x + width)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_comparison.png', dpi=150)
    plt.close()
    print(f"✅ Model comparison saved to {save_dir}/model_comparison.png")

def generate_all_plots(df, results_df=None):
    """Generate all visualizations"""
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    # Create output directory
    os.makedirs('visualizations/output', exist_ok=True)
    
    # Generate plots
    plot_feature_distributions(df)
    plot_correlation_matrix(df)
    plot_rain_distribution(df)
    plot_seasonal_rain(df)
    
    if results_df is not None and not results_df.empty:
        plot_model_comparison(results_df)
    
    print("\n✅ All visualizations generated successfully!")
    print(f"📁 Saved to: visualizations/output/")

if __name__ == "__main__":
    # Test the script
    print("This script generates visualizations from the dataset.")
    print("Run it from the main training pipeline.")