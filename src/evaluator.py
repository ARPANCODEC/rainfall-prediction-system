import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, classification_report

class ModelEvaluator:
    def __init__(self, model, preprocessor, X_test, y_test):
        self.model = model
        self.preprocessor = preprocessor
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = None
        self.y_pred_proba = None
        
    def evaluate(self):
        """Make predictions and evaluate"""
        self.y_pred = self.model.predict(self.X_test)
        if hasattr(self.model, 'predict_proba'):
            self.y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        return self.y_pred, self.y_pred_proba
    
    def get_metrics(self):
        """Get all evaluation metrics"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        return {
            'Accuracy': accuracy_score(self.y_test, self.y_pred),
            'Precision': precision_score(self.y_test, self.y_pred),
            'Recall': recall_score(self.y_test, self.y_pred),
            'F1 Score': f1_score(self.y_test, self.y_pred),
            'ROC AUC': roc_auc_score(self.y_test, self.y_pred_proba)
        }
    
    def plot_confusion_matrix(self, save_path='visualizations/output/confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(self.y_test, self.y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Rain', 'Rain'], yticklabels=['No Rain', 'Rain'])
        ax.set_title('Confusion Matrix', fontsize=14)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        return fig
    
    def plot_roc_curve(self, save_path='visualizations/output/roc_curve.png'):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(self.y_test, self.y_pred_proba)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label='ROC Curve', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        return fig
    
    def plot_feature_importance(self, feature_names, save_path='visualizations/output/feature_importance.png', top_n=15):
        """Plot feature importance"""
        if hasattr(self.model.named_steps['classifier'], 'feature_importances_'):
            importances = self.model.named_steps['classifier'].feature_importances_
            
            # Get feature names from preprocessor
            feature_importance_df = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False).head(top_n)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(feature_importance_df['feature'], feature_importance_df['importance'])
            ax.set_xlabel('Importance', fontsize=12)
            ax.set_title(f'Top {top_n} Feature Importances', fontsize=14)
            ax.invert_yaxis()
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()
            return fig
        return None
    
    def get_classification_report(self):
        """Get classification report"""
        return classification_report(self.y_test, self.y_pred, 
                                     target_names=['No Rain', 'Rain'], output_dict=True)