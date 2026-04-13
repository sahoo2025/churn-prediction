import numpy as np
import pandas as pd
import joblib
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import DataPreprocessor

class ChurnPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metadata = None
        
    def load_model_and_preprocessor(self):
        """Load the trained model and preprocessor"""
        try:
            # Load model
            self.model = joblib.load('../models/churn_model.pkl')
            
            # Load preprocessor
            self.preprocessor = joblib.load('../models/preprocessor.pkl')
            
            # Load metadata
            self.metadata = joblib.load('../models/model_metadata.pkl')
            
            print(f"Model loaded successfully: {self.metadata['model_name']}")
            print(f"Model F1 Score: {self.metadata['best_score']:.4f}")
            
        except Exception as e:
            print(f"Error loading model or preprocessor: {e}")
            print("Please make sure you have trained the model first by running:")
            print("python src/data_preprocessing.py")
            print("python src/train_model.py")
            return False
        
        return True
    
    def predict_single(self, customer_data):
        """Make prediction for a single customer"""
        try:
            # Preprocess the data
            processed_data = self.preprocessor.preprocess_single_record(customer_data)
            
            # Make prediction
            prediction = self.model.predict(processed_data)[0]
            prediction_proba = self.model.predict_proba(processed_data)[0]
            
            # Convert back to original labels
            churn_label = self.preprocessor.label_encoders['Churn'].inverse_transform([prediction])[0]
            
            # Get probability for positive class (churn)
            churn_probability = prediction_proba[1]
            
            return {
                'prediction': churn_label,
                'probability': churn_probability,
                'confidence': max(prediction_proba)
            }
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None
    
    def predict_batch(self, customer_data_list):
        """Make predictions for multiple customers"""
        results = []
        for i, customer_data in enumerate(customer_data_list):
            print(f"Processing customer {i+1}/{len(customer_data_list)}...")
            result = self.predict_single(customer_data)
            results.append(result)
        return results
    
    def get_feature_importance(self):
        """Get feature importance or coefficients"""
        if hasattr(self.model, 'feature_importances_'):
            # For tree-based models
            importances = self.model.feature_importances_
            feature_names = self.preprocessor.feature_columns
            
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
        
        elif hasattr(self.model, 'coef_'):
            # For linear models
            coefficients = self.model.coef_[0]
            feature_names = self.preprocessor.feature_columns
            
            return pd.DataFrame({
                'feature': feature_names,
                'coefficient': coefficients
            }).sort_values('coefficient', key=abs, ascending=False)
        
        else:
            return None

def create_sample_customer():
    """Create a sample customer for testing"""
    return {
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'Yes',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.50,
        'TotalCharges': 906.00
    }

def interactive_prediction():
    """Interactive prediction from user input"""
    print("\n" + "="*60)
    print("INTERACTIVE CHURN PREDICTION")
    print("="*60)
    
    # Get customer data from user
    customer_data = {}
    
    # Basic demographics
    customer_data['gender'] = input("Gender (Male/Female): ").strip()
    customer_data['SeniorCitizen'] = int(input("Senior Citizen (0/1): ").strip())
    customer_data['Partner'] = input("Partner (Yes/No): ").strip()
    customer_data['Dependents'] = input("Dependents (Yes/No): ").strip()
    
    # Service information
    customer_data['tenure'] = int(input("Tenure (months): ").strip())
    customer_data['PhoneService'] = input("Phone Service (Yes/No): ").strip()
    customer_data['MultipleLines'] = input("Multiple Lines (Yes/No/No phone service): ").strip()
    customer_data['InternetService'] = input("Internet Service (DSL/Fiber optic/No): ").strip()
    customer_data['OnlineSecurity'] = input("Online Security (Yes/No/No internet service): ").strip()
    customer_data['OnlineBackup'] = input("Online Backup (Yes/No/No internet service): ").strip()
    customer_data['DeviceProtection'] = input("Device Protection (Yes/No/No internet service): ").strip()
    customer_data['TechSupport'] = input("Tech Support (Yes/No/No internet service): ").strip()
    customer_data['StreamingTV'] = input("Streaming TV (Yes/No/No internet service): ").strip()
    customer_data['StreamingMovies'] = input("Streaming Movies (Yes/No/No internet service): ").strip()
    
    # Contract and billing
    customer_data['Contract'] = input("Contract (Month-to-month/One year/Two year): ").strip()
    customer_data['PaperlessBilling'] = input("Paperless Billing (Yes/No): ").strip()
    customer_data['PaymentMethod'] = input("Payment Method (Electronic check/Mailed check/Bank transfer/Credit card): ").strip()
    customer_data['MonthlyCharges'] = float(input("Monthly Charges: ").strip())
    customer_data['TotalCharges'] = float(input("Total Charges: ").strip())
    
    return customer_data

def main():
    """Main function for prediction"""
    print("CHURN PREDICTION SYSTEM")
    print("="*40)
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    # Load model and preprocessor
    if not predictor.load_model_and_preprocessor():
        return
    
    # Ask user for prediction mode
    print("\nChoose prediction mode:")
    print("1. Use sample customer data")
    print("2. Interactive input")
    print("3. Batch prediction from file")
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == '1':
        # Use sample data
        print("\nUsing sample customer data...")
        customer_data = create_sample_customer()
        result = predictor.predict_single(customer_data)
        
        print("\n" + "="*40)
        print("PREDICTION RESULTS")
        print("="*40)
        print(f"Prediction: {result['prediction']}")
        print(f"Churn Probability: {result['probability']:.2%}")
        print(f"Model Confidence: {result['confidence']:.2%}")
        
        if result['prediction'] == 'Yes':
            print("\n⚠️  This customer is likely to CHURN!")
            print("Consider retention strategies.")
        else:
            print("\n✅ This customer is likely to STAY!")
            
    elif choice == '2':
        # Interactive input
        customer_data = interactive_prediction()
        result = predictor.predict_single(customer_data)
        
        print("\n" + "="*40)
        print("PREDICTION RESULTS")
        print("="*40)
        print(f"Prediction: {result['prediction']}")
        print(f"Churn Probability: {result['probability']:.2%}")
        print(f"Model Confidence: {result['confidence']:.2%}")
        
        if result['prediction'] == 'Yes':
            print("\n⚠️  This customer is likely to CHURN!")
            print("Consider retention strategies.")
        else:
            print("\n✅ This customer is likely to STAY!")
            
    elif choice == '3':
        # Batch prediction
        file_path = input("Enter CSV file path for batch prediction: ").strip()
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} customers for prediction...")
            
            customer_data_list = df.to_dict('records')
            results = predictor.predict_batch(customer_data_list)
            
            # Add results to dataframe
            df['prediction'] = [r['prediction'] for r in results]
            df['churn_probability'] = [r['probability'] for r in results]
            df['confidence'] = [r['confidence'] for r in results]
            
            # Save results
            output_path = file_path.replace('.csv', '_predictions.csv')
            df.to_csv(output_path, index=False)
            print(f"Results saved to: {output_path}")
            
            # Summary statistics
            churn_count = sum(1 for r in results if r['prediction'] == 'Yes')
            print(f"\nSummary:")
            print(f"Total customers: {len(results)}")
            print(f"Predicted to churn: {churn_count} ({churn_count/len(results):.1%})")
            print(f"Predicted to stay: {len(results) - churn_count} ({(len(results) - churn_count)/len(results):.1%})")
            
        except Exception as e:
            print(f"Error processing batch prediction: {e}")
    
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()
