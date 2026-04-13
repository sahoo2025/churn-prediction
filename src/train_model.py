import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add the current directory to Python path to import DataPreprocessor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import DataPreprocessor

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
    def load_data(self):
        """Load preprocessed data"""
        X_train = np.load('../models/X_train.npy')
        X_test = np.load('../models/X_test.npy')
        y_train = np.load('../models/y_train.npy')
        y_test = np.load('../models/y_test.npy')
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("Training Logistic Regression...")
        model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced'
        )
        model.fit(X_train, y_train)
        self.models['Logistic Regression'] = model
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            max_depth=10
        )
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        return model
    
    def train_decision_tree(self, X_train, y_train):
        """Train Decision Tree model"""
        print("Training Decision Tree...")
        model = DecisionTreeClassifier(
            random_state=42,
            class_weight='balanced',
            max_depth=8
        )
        model.fit(X_train, y_train)
        self.models['Decision Tree'] = model
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        if not XGBOOST_AVAILABLE:
            print("Skipping XGBoost - not available")
            return None
            
        print("Training XGBoost...")
        model = xgb.XGBClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            use_label_encoder=False
        )
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        else:
            metrics['roc_auc'] = 0
        
        return metrics
    
    def train_all_models(self):
        """Train all models and find the best one"""
        # Load data
        X_train, X_test, y_train, y_test = self.load_data()
        
        # Train all models
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_decision_tree(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        
        # Evaluate all models
        results = {}
        for name, model in self.models.items():
            metrics = self.evaluate_model(model, X_test, y_test, name)
            results[name] = metrics
            
            # Update best model based on F1 score
            if metrics['f1_score'] > self.best_score:
                self.best_score = metrics['f1_score']
                self.best_model = model
                self.best_model_name = name
        
        return results
    
    def save_best_model(self):
        """Save the best performing model"""
        if self.best_model is not None:
            model_path = '../models/churn_model.pkl'
            joblib.dump(self.best_model, model_path)
            
            # Save model metadata
            metadata = {
                'model_name': self.best_model_name,
                'best_score': self.best_score,
                'feature_columns': self.load_feature_columns()
            }
            joblib.dump(metadata, '../models/model_metadata.pkl')
            
            print(f"Best model '{self.best_model_name}' saved with F1 score: {self.best_score:.4f}")
    
    def load_feature_columns(self):
        """Load feature columns from preprocessor"""
        preprocessor = joblib.load('../models/preprocessor.pkl')
        return preprocessor.feature_columns
    
    def print_results(self, results):
        """Print model comparison results"""
        print("\n" + "="*80)
        print("MODEL COMPARISON RESULTS")
        print("="*80)
        
        df_results = pd.DataFrame(results).T
        df_results = df_results.sort_values('f1_score', ascending=False)
        
        print(df_results.round(4))
        
        print(f"\nBest Model: {self.best_model_name}")
        print(f"Best F1 Score: {self.best_score:.4f}")
        print("="*80)

def main():
    """Main function to run model training"""
    print("Starting model training...")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train all models
    results = trainer.train_all_models()
    
    # Print results
    trainer.print_results(results)
    
    # Save best model
    trainer.save_best_model()
    
    print("\nModel training completed successfully!")

if __name__ == "__main__":
    main()
