from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import joblib
import sys
import os
from flask_cors import CORS

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_preprocessing import DataPreprocessor

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables for model and preprocessor
model = None
preprocessor = None
metadata = None

def load_model():
    """Load the trained model and preprocessor"""
    global model, preprocessor, metadata
    
    try:
        # Load model
        model = joblib.load('../models/churn_model.pkl')
        
        # Load preprocessor
        preprocessor = joblib.load('../models/preprocessor.pkl')
        
        # Load metadata
        metadata = joblib.load('../models/model_metadata.pkl')
        
        print(f"Model loaded successfully: {metadata['model_name']}")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Customer Churn Prediction API',
        'version': '1.0.0',
        'endpoints': {
            '/predict': 'POST - Predict churn for a single customer',
            '/predict_batch': 'POST - Predict churn for multiple customers',
            '/model_info': 'GET - Get model information',
            '/health': 'GET - Health check'
        }
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    if model is not None and preprocessor is not None:
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'model_type': metadata['model_name'] if metadata else 'Unknown'
        })
    else:
        return jsonify({
            'status': 'unhealthy',
            'model_loaded': False
        }), 500

@app.route('/model_info')
def model_info():
    """Get model information"""
    if metadata is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_name': metadata['model_name'],
        'best_score': metadata['best_score'],
        'feature_count': len(metadata['feature_columns']),
        'features': metadata['feature_columns']
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict churn for a single customer"""
    try:
        # Check if model is loaded
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get customer data from request
        customer_data = request.get_json()
        
        if not customer_data:
            return jsonify({'error': 'No customer data provided'}), 400
        
        # Validate required fields
        required_fields = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges'
        ]
        
        missing_fields = [field for field in required_fields if field not in customer_data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}'
            }), 400
        
        # Preprocess the data
        processed_data = preprocessor.preprocess_single_record(customer_data)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        # Convert back to original labels
        churn_label = preprocessor.label_encoders['Churn'].inverse_transform([prediction])[0]
        
        # Get probability for positive class (churn)
        churn_probability = prediction_proba[1]
        
        return jsonify({
            'prediction': churn_label,
            'churn_probability': round(churn_probability, 4),
            'confidence': round(max(prediction_proba), 4),
            'probabilities': {
                'no_churn': round(prediction_proba[0], 4),
                'churn': round(prediction_proba[1], 4)
            },
            'model_used': metadata['model_name'],
            'customer_data': customer_data
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict churn for multiple customers"""
    try:
        # Check if model is loaded
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get customer data from request
        data = request.get_json()
        
        if not data or 'customers' not in data:
            return jsonify({'error': 'No customer data provided'}), 400
        
        customers = data['customers']
        
        if not isinstance(customers, list):
            return jsonify({'error': 'Customers data must be a list'}), 400
        
        results = []
        
        for i, customer_data in enumerate(customers):
            try:
                # Validate required fields
                required_fields = [
                    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
                    'MonthlyCharges', 'TotalCharges'
                ]
                
                missing_fields = [field for field in required_fields if field not in customer_data]
                if missing_fields:
                    results.append({
                        'customer_index': i,
                        'error': f'Missing required fields: {missing_fields}'
                    })
                    continue
                
                # Preprocess the data
                processed_data = preprocessor.preprocess_single_record(customer_data)
                
                # Make prediction
                prediction = model.predict(processed_data)[0]
                prediction_proba = model.predict_proba(processed_data)[0]
                
                # Convert back to original labels
                churn_label = preprocessor.label_encoders['Churn'].inverse_transform([prediction])[0]
                
                # Get probability for positive class (churn)
                churn_probability = prediction_proba[1]
                
                results.append({
                    'customer_index': i,
                    'prediction': churn_label,
                    'churn_probability': round(churn_probability, 4),
                    'confidence': round(max(prediction_proba), 4),
                    'probabilities': {
                        'no_churn': round(prediction_proba[0], 4),
                        'churn': round(prediction_proba[1], 4)
                    }
                })
                
            except Exception as e:
                results.append({
                    'customer_index': i,
                    'error': str(e)
                })
        
        # Summary statistics
        successful_predictions = [r for r in results if 'prediction' in r]
        churn_count = sum(1 for r in successful_predictions if r['prediction'] == 'Yes')
        
        return jsonify({
            'results': results,
            'summary': {
                'total_customers': len(customers),
                'successful_predictions': len(successful_predictions),
                'failed_predictions': len(results) - len(successful_predictions),
                'predicted_to_churn': churn_count,
                'predicted_to_stay': len(successful_predictions) - churn_count,
                'churn_rate': round(churn_count / len(successful_predictions), 4) if successful_predictions else 0
            },
            'model_used': metadata['model_name']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/sample_customer', methods=['GET'])
def get_sample_customer():
    """Get a sample customer data structure for testing"""
    sample_customer = {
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
    
    return jsonify({
        'sample_customer': sample_customer,
        'usage': 'POST this data to /predict endpoint for single prediction',
        'batch_usage': 'POST a list of such objects to /predict_batch endpoint'
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Load model before starting the server
    if load_model():
        print("Starting Flask server...")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("Failed to load model. Server not started.")
