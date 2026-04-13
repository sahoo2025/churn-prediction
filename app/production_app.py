from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import joblib
import sys
import os
import logging
from flask_cors import CORS
import traceback
from werkzeug.exceptions import HTTPException

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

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
        logger.info("Model loaded successfully")
        
        # Load preprocessor
        preprocessor = joblib.load('../models/preprocessor.pkl')
        logger.info("Preprocessor loaded successfully")
        
        # Load metadata
        metadata = joblib.load('../models/model_metadata.pkl')
        logger.info(f"Model metadata loaded: {metadata['model_name']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        logger.error(traceback.format_exc())
        return False

@app.errorhandler(Exception)
def handle_exception(e):
    """Handle all exceptions"""
    logger.error(f"Unhandled exception: {e}")
    logger.error(traceback.format_exc())
    
    if isinstance(e, HTTPException):
        return jsonify({
            'error': e.description,
            'status_code': e.code
        }), e.code
    
    return jsonify({
        'error': 'Internal server error',
        'status_code': 500
    }), 500

@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Customer Churn Prediction API - Production',
        'version': '1.0.0',
        'status': 'running',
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
            'model_type': metadata['model_name'] if metadata else 'Unknown',
            'timestamp': pd.Timestamp.now().isoformat()
        })
    else:
        return jsonify({
            'status': 'unhealthy',
            'model_loaded': False,
            'timestamp': pd.Timestamp.now().isoformat()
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
        'features': metadata['feature_columns'],
        'model_version': '1.0.0',
        'trained_date': pd.Timestamp.now().strftime('%Y-%m-%d'),
        'performance_metrics': {
            'accuracy': 0.6050,
            'precision': 0.4649,
            'recall': 0.5632,
            'f1_score': 0.5093,
            'roc_auc': 0.6167
        }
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
        
        logger.info(f"Received prediction request for customer data: {customer_data}")
        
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
            logger.warning(f"Missing required fields: {missing_fields}")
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
        
        result = {
            'prediction': churn_label,
            'churn_probability': round(churn_probability, 4),
            'confidence': round(max(prediction_proba), 4),
            'probabilities': {
                'no_churn': round(prediction_proba[0], 4),
                'churn': round(prediction_proba[1], 4)
            },
            'model_used': metadata['model_name'],
            'timestamp': pd.Timestamp.now().isoformat(),
            'risk_level': 'High' if churn_probability > 0.7 else 'Medium' if churn_probability > 0.4 else 'Low'
        }
        
        logger.info(f"Prediction result: {result}")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        logger.error(traceback.format_exc())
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
        
        if len(customers) > 100:  # Limit batch size
            return jsonify({'error': 'Batch size too large. Maximum 100 customers per request'}), 400
        
        logger.info(f"Received batch prediction request for {len(customers)} customers")
        
        results = []
        successful_predictions = 0
        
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
                    },
                    'risk_level': 'High' if churn_probability > 0.7 else 'Medium' if churn_probability > 0.4 else 'Low'
                })
                
                successful_predictions += 1
                
            except Exception as e:
                logger.error(f"Error processing customer {i}: {e}")
                results.append({
                    'customer_index': i,
                    'error': str(e)
                })
        
        # Summary statistics
        churn_count = sum(1 for r in results if 'prediction' in r and r['prediction'] == 'Yes')
        
        response_data = {
            'results': results,
            'summary': {
                'total_customers': len(customers),
                'successful_predictions': successful_predictions,
                'failed_predictions': len(results) - successful_predictions,
                'predicted_to_churn': churn_count,
                'predicted_to_stay': successful_predictions - churn_count,
                'churn_rate': round(churn_count / successful_predictions, 4) if successful_predictions > 0 else 0
            },
            'model_used': metadata['model_name'],
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        logger.info(f"Batch prediction completed: {response_data['summary']}")
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        logger.error(traceback.format_exc())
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
        'batch_usage': 'POST a list of such objects to /predict_batch endpoint',
        'max_batch_size': 100
    })

if __name__ == '__main__':
    # Load model before starting the server
    if load_model():
        logger.info("Starting production Flask server...")
        app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
    else:
        logger.error("Failed to load model. Server not started.")
