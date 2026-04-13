import requests
import json

# Base URL for the API
BASE_URL = "http://localhost:5000"

def test_api():
    """Test the Flask API endpoints"""
    
    print("Testing Customer Churn Prediction API")
    print("="*50)
    
    # Test health endpoint
    print("\n1. Testing /health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the API. Make sure the Flask server is running.")
        return
    except Exception as e:
        print(f"Error: {e}")
        return
    
    # Test model info endpoint
    print("\n2. Testing /model_info endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/model_info")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test sample customer endpoint
    print("\n3. Testing /sample_customer endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/sample_customer")
        print(f"Status Code: {response.status_code}")
        sample_data = response.json()
        print(f"Sample Customer Data: {json.dumps(sample_data, indent=2)}")
        
        # Use sample data for prediction test
        customer_data = sample_data['sample_customer']
        
        # Test single prediction
        print("\n4. Testing /predict endpoint...")
        response = requests.post(
            f"{BASE_URL}/predict",
            json=customer_data,
            headers={'Content-Type': 'application/json'}
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        # Test batch prediction
        print("\n5. Testing /predict_batch endpoint...")
        batch_data = {
            'customers': [customer_data, customer_data]
        }
        response = requests.post(
            f"{BASE_URL}/predict_batch",
            json=batch_data,
            headers={'Content-Type': 'application/json'}
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n" + "="*50)
    print("API Testing Complete!")

if __name__ == "__main__":
    test_api()
