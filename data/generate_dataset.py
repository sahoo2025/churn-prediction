import pandas as pd
import numpy as np
from datetime import datetime
import random

def generate_churn_dataset(n_samples=5000, random_state=42):
    """
    Generate a synthetic telecom customer churn dataset
    """
    np.random.seed(random_state)
    random.seed(random_state)
    
    data = {
        'customerID': [f'CUST{i:05d}' for i in range(1, n_samples + 1)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70]),
        'tenure': np.random.randint(1, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.40, 0.50, 0.10]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.20]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.30, 0.50, 0.20]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.35, 0.45, 0.20]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.35, 0.45, 0.20]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.25, 0.55, 0.20]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.40, 0.40, 0.20]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.40, 0.40, 0.20]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.20]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.60, 0.40]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], 
                                        n_samples, p=[0.35, 0.20, 0.25, 0.20])
    }
    
    df = pd.DataFrame(data)
    
    # Generate monthly charges based on services
    base_charges = np.random.normal(50, 20, n_samples)
    df['MonthlyCharges'] = np.clip(base_charges + 
                                   (df['InternetService'] == 'Fiber optic') * 30 +
                                   (df['InternetService'] == 'DSL') * 15 +
                                   (df['MultipleLines'] == 'Yes') * 10 +
                                   (df['OnlineSecurity'] == 'Yes') * 5 +
                                   (df['OnlineBackup'] == 'Yes') * 5 +
                                   (df['DeviceProtection'] == 'Yes') * 5 +
                                   (df['TechSupport'] == 'Yes') * 8 +
                                   (df['StreamingTV'] == 'Yes') * 7 +
                                   (df['StreamingMovies'] == 'Yes') * 7,
                                   18, 150)
    
    # Calculate total charges
    df['TotalCharges'] = df['MonthlyCharges'] * df['tenure'] + np.random.normal(0, 10, n_samples)
    df['TotalCharges'] = np.maximum(df['TotalCharges'], 0)
    
    # Generate churn based on features (more likely for certain conditions)
    churn_prob = np.zeros(n_samples)
    
    # Higher churn for month-to-month contracts
    churn_prob += (df['Contract'] == 'Month-to-month') * 0.3
    
    # Higher churn for fiber optic users
    churn_prob += (df['InternetService'] == 'Fiber optic') * 0.15
    
    # Higher churn for electronic check payments
    churn_prob += (df['PaymentMethod'] == 'Electronic check') * 0.1
    
    # Lower churn for longer tenure
    churn_prob -= (df['tenure'] / 72) * 0.3
    
    # Higher churn for higher monthly charges
    churn_prob += (df['MonthlyCharges'] > 80) * 0.1
    
    # Higher churn for no tech support
    churn_prob += (df['TechSupport'] == 'No') * 0.1
    
    # Convert to probability and generate churn
    churn_prob = np.clip(churn_prob + np.random.normal(0, 0.1, n_samples), 0, 1)
    df['Churn'] = np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])  # Base churn rate ~27%
    df.loc[churn_prob > 0.5, 'Churn'] = 'Yes'
    
    return df

if __name__ == "__main__":
    # Generate dataset
    df = generate_churn_dataset(5000)
    
    # Save to CSV
    df.to_csv('churn.csv', index=False)
    print(f"Dataset generated with {len(df)} samples")
    print(f"Churn rate: {df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
    print("\nDataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
