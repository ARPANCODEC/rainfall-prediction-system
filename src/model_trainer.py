import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor
        self.models = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__max_depth': [10, 20, None],
                    'classifier__min_samples_split': [2, 5, 10],
                    'classifier__min_samples_leaf': [1, 2, 4]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'classifier__n_estimators': [50, 100],
                    'classifier__learning_rate': [0.05, 0.1],
                    'classifier__max_depth': [3, 5]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(max_iter=1000, random_state=42),
                'params': {
                    'classifier__C': [0.1, 1.0, 10.0],
                    'classifier__solver': ['liblinear', 'lbfgs']
                }
            },
            'KNN': {
                'model': KNeighborsClassifier(),
                'params': {
                    'classifier__n_neighbors': [3, 5, 7, 9],
                    'classifier__weights': ['uniform', 'distance']
                }
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'classifier__max_depth': [5, 10, 15, None],
                    'classifier__min_samples_split': [2, 5, 10],
                    'classifier__min_samples_leaf': [1, 2, 4]
                }
            },
            'SVM': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'classifier__C': [0.1, 1.0, 10.0],
                    'classifier__gamma': ['scale', 'auto'],
                    'classifier__kernel': ['rbf', 'poly']
                }
            }
        }
        self.best_model = None
        self.best_model_name = None
        self.results = []
        
    def train_models(self, X_train, y_train, X_test, y_test, cv=3):
        """Train and evaluate all models"""
        print("\n" + "="*70)
        print("TRAINING MODELS")
        print("="*70)
        
        for name, config in self.models.items():
            print(f"\n🔄 Training {name}...")
            
            # Create pipeline with SMOTE
            pipeline = ImbPipeline([
                ('preprocessor', self.preprocessor),
                ('smote', SMOTE(random_state=42, sampling_strategy=0.5)),
                ('classifier', config['model'])
            ])
            
            # Grid search
            grid_search = GridSearchCV(
                pipeline,
                config['params'],
                cv=cv,
                scoring='f1',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Evaluate best model
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Cross-validation score
            cv_scores = cross_val_score(
                pipeline.set_params(**grid_search.best_params_),
                X_train, y_train, cv=3, scoring='f1'
            )
            
            result = {
                'Model': name,
                'Best Params': str(grid_search.best_params_),
                'Accuracy': accuracy,
                'F1 Score': f1,
                'ROC AUC': roc_auc,
                'CV F1 Mean': cv_scores.mean(),
                'CV F1 Std': cv_scores.std()
            }
            self.results.append(result)
            
            print(f"   ✅ F1 Score: {f1:.3f} | Accuracy: {accuracy:.3f} | ROC AUC: {roc_auc:.3f}")
            
            # Save best model
            if self.best_model is None or f1 > max([r['F1 Score'] for r in self.results[:-1]]):
                self.best_model = best_model
                self.best_model_name = name
        
        # Save results to CSV
        results_df = pd.DataFrame(self.results)
        results_df.to_csv('visualizations/output/model_results.csv', index=False)
        
        print(f"\n🏆 Best Model: {self.best_model_name}")
        return self.results
    
    def save_best_model(self, filepath='data/models/best_model.pkl'):
        """Save the best model"""
        if self.best_model is None:
            raise ValueError("No model trained yet")
        joblib.dump(self.best_model, filepath)
        print(f"✅ Best model saved to {filepath}")
    
    def load_best_model(self, filepath='data/models/best_model.pkl'):
        """Load the best model"""
        self.best_model = joblib.load(filepath)
        return self.best_model
    
    def get_results_df(self):
        """Get results as DataFrame"""
        return pd.DataFrame(self.results)