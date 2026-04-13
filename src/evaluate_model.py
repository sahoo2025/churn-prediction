import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
import joblib
import os
import sys

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import DataPreprocessor

class ModelEvaluator:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.X_test = None
        self.y_test = None
        
    def load_model_and_data(self):
        """Load the trained model and test data"""
        # Load model
        self.model = joblib.load('../models/churn_model.pkl')
        
        # Load preprocessor
        self.preprocessor = joblib.load('../models/preprocessor.pkl')
        
        # Load test data
        self.X_test = np.load('../models/X_test.npy')
        self.y_test = np.load('../models/y_test.npy')
        
        # Load metadata
        self.metadata = joblib.load('../models/model_metadata.pkl')
        
    def calculate_metrics(self):
        """Calculate comprehensive metrics"""
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1_score': f1_score(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, y_pred_proba)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def plot_confusion_matrix(self, y_pred, save_path='../models/confusion_matrix.png'):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_roc_curve(self, y_pred_proba, save_path='../models/roc_curve.png'):
        """Plot and save ROC curve"""
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, 
                label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return fpr, tpr, auc_score
    
    def plot_precision_recall_curve(self, y_pred_proba, save_path='../models/pr_curve.png'):
        """Plot and save Precision-Recall curve"""
        precision, recall, _ = precision_recall_curve(self.y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall Curve')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return precision, recall
    
    def plot_feature_importance(self, save_path='../models/feature_importance.png'):
        """Plot feature importance for tree-based models"""
        if hasattr(self.model, 'feature_importances_'):
            # For tree-based models
            importances = self.model.feature_importances_
            feature_names = self.preprocessor.feature_columns
            
            # Create DataFrame for better visualization
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Plot top 15 features
            top_features = feature_importance_df.head(15)
            
            plt.figure(figsize=(10, 8))
            sns.barplot(data=top_features, x='importance', y='feature')
            plt.title('Top 15 Feature Importance')
            plt.xlabel('Importance')
            plt.ylabel('Features')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
            
            return feature_importance_df
        else:
            print("Feature importance not available for this model type")
            return None
    
    def plot_coefficients(self, save_path='../models/feature_coefficients.png'):
        """Plot coefficients for linear models"""
        if hasattr(self.model, 'coef_'):
            coefficients = self.model.coef_[0]
            feature_names = self.preprocessor.feature_columns
            
            # Create DataFrame for better visualization
            coef_df = pd.DataFrame({
                'feature': feature_names,
                'coefficient': coefficients
            }).sort_values('coefficient', key=abs, ascending=False)
            
            # Plot top 15 coefficients by absolute value
            top_coefs = coef_df.head(15)
            
            plt.figure(figsize=(10, 8))
            colors = ['red' if x < 0 else 'blue' for x in top_coefs['coefficient']]
            sns.barplot(data=top_coefs, x='coefficient', y='feature', palette=colors)
            plt.title('Top 15 Feature Coefficients')
            plt.xlabel('Coefficient Value')
            plt.ylabel('Features')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
            
            return coef_df
        else:
            print("Coefficients not available for this model type")
            return None
    
    def generate_classification_report(self, y_pred):
        """Generate detailed classification report"""
        return classification_report(self.y_test, y_pred, 
                                   target_names=['No Churn', 'Churn'])
    
    def create_evaluation_report(self):
        """Create comprehensive evaluation report"""
        print("="*80)
        print("MODEL EVALUATION REPORT")
        print("="*80)
        
        # Calculate metrics
        metrics, y_pred, y_pred_proba = self.calculate_metrics()
        
        # Print model information
        print(f"Model Type: {self.metadata['model_name']}")
        print(f"Best F1 Score (during training): {self.metadata['best_score']:.4f}")
        print(f"Test Set Size: {len(self.y_test)}")
        print(f"Churn Rate in Test Set: {np.mean(self.y_test):.2%}")
        print()
        
        # Print metrics
        print("PERFORMANCE METRICS:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"{metric.upper():<15}: {value:.4f}")
        print()
        
        # Print classification report
        print("CLASSIFICATION REPORT:")
        print("-" * 40)
        print(self.generate_classification_report(y_pred))
        print()
        
        # Create visualizations
        print("GENERATING VISUALIZATIONS...")
        print("-" * 40)
        
        # Confusion Matrix
        print("Creating Confusion Matrix...")
        cm = self.plot_confusion_matrix(y_pred)
        
        # ROC Curve
        print("Creating ROC Curve...")
        fpr, tpr, auc_score = self.plot_roc_curve(y_pred_proba)
        
        # Precision-Recall Curve
        print("Creating Precision-Recall Curve...")
        precision, recall = self.plot_precision_recall_curve(y_pred_proba)
        
        # Feature Importance/Coefficients
        print("Creating Feature Analysis...")
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = self.plot_feature_importance()
        elif hasattr(self.model, 'coef_'):
            coefficients = self.plot_coefficients()
        
        print("All visualizations saved to ../models/ directory")
        print("="*80)
        
        return metrics

def main():
    """Main function to run model evaluation"""
    print("Starting model evaluation...")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load model and data
    evaluator.load_model_and_data()
    
    # Create evaluation report
    metrics = evaluator.create_evaluation_report()
    
    print("\nModel evaluation completed successfully!")
    print(f"Final ROC AUC Score: {metrics['roc_auc']:.4f}")

if __name__ == "__main__":
    main()
