import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data(self, file_path):
        """Load the dataset"""
        return pd.read_csv(file_path)
    
    def clean_data(self, df):
        """Clean and preprocess the data"""
        # Create a copy to avoid modifying original dataframe
        df_clean = df.copy()
        
        # Handle missing values
        # For TotalCharges, fill with MonthlyCharges * tenure for missing values
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
        mask = df_clean['TotalCharges'].isna()
        df_clean.loc[mask, 'TotalCharges'] = df_clean.loc[mask, 'MonthlyCharges'] * df_clean.loc[mask, 'tenure']
        
        # Drop customerID as it's not useful for prediction
        if 'customerID' in df_clean.columns:
            df_clean = df_clean.drop('customerID', axis=1)
        
        return df_clean
    
    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features using label encoding"""
        df_encoded = df.copy()
        
        # Identify categorical columns
        categorical_columns = df_encoded.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target variable from categorical columns if present
        if 'Churn' in categorical_columns:
            categorical_columns.remove('Churn')
        
        for column in categorical_columns:
            if fit:
                le = LabelEncoder()
                df_encoded[column] = le.fit_transform(df_encoded[column])
                self.label_encoders[column] = le
            else:
                if column in self.label_encoders:
                    # Handle unseen labels by assigning a default value
                    le = self.label_encoders[column]
                    unique_values = set(df_encoded[column].unique())
                    known_values = set(le.classes_)
                    
                    # Replace unseen values with the most common known value
                    unseen_values = unique_values - known_values
                    if unseen_values:
                        most_common = le.transform([le.classes_[0]])[0]  # Use first class as default
                        for val in unseen_values:
                            df_encoded.loc[df_encoded[column] == val, column] = le.classes_[0]
                    
                    df_encoded[column] = le.transform(df_encoded[column])
        
        return df_encoded
    
    def encode_target(self, df, fit=True):
        """Encode the target variable"""
        df_encoded = df.copy()
        
        if fit:
            le = LabelEncoder()
            df_encoded['Churn'] = le.fit_transform(df_encoded['Churn'])
            self.label_encoders['Churn'] = le
        else:
            if 'Churn' in self.label_encoders:
                le = self.label_encoders['Churn']
                df_encoded['Churn'] = le.transform(df_encoded['Churn'])
        
        return df_encoded
    
    def scale_features(self, X, fit=True):
        """Scale numerical features"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def prepare_data(self, file_path, test_size=0.2, random_state=42):
        """Complete data preparation pipeline"""
        # Load and clean data
        df = self.load_data(file_path)
        df_clean = self.clean_data(df)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_clean, fit=True)
        
        # Encode target variable
        df_encoded = self.encode_target(df_encoded, fit=True)
        
        # Separate features and target
        X = df_encoded.drop('Churn', axis=1)
        y = df_encoded['Churn']
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scale_features(X, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_single_record(self, record):
        """Preprocess a single record for prediction"""
        # Convert to DataFrame if it's a dict
        if isinstance(record, dict):
            record_df = pd.DataFrame([record])
        else:
            record_df = record.copy()
        
        # Clean data
        record_clean = self.clean_data(record_df)
        
        # Encode categorical features
        record_encoded = self.encode_categorical_features(record_clean, fit=False)
        
        # Ensure all expected columns are present
        for col in self.feature_columns:
            if col not in record_encoded.columns:
                record_encoded[col] = 0
        
        # Reorder columns to match training data
        record_encoded = record_encoded[self.feature_columns]
        
        # Scale features
        record_scaled = self.scale_features(record_encoded, fit=False)
        
        return record_scaled
    
    def save_preprocessor(self, file_path):
        """Save the preprocessor object"""
        joblib.dump(self, file_path)
    
    @classmethod
    def load_preprocessor(cls, file_path):
        """Load a saved preprocessor object"""
        return joblib.load(file_path)

def main():
    """Main function to run data preprocessing"""
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Prepare data
    X_train, X_test, y_train, y_test = preprocessor.prepare_data('../data/churn.csv')
    
    # Save preprocessor
    os.makedirs('../models', exist_ok=True)
    preprocessor.save_preprocessor('../models/preprocessor.pkl')
    
    # Save processed data for training
    np.save('../models/X_train.npy', X_train)
    np.save('../models/X_test.npy', X_test)
    np.save('../models/y_train.npy', y_train)
    np.save('../models/y_test.npy', y_test)
    
    print("Data preprocessing completed successfully!")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Feature columns: {len(preprocessor.feature_columns)}")
    print(f"Churn distribution - Train: {np.bincount(y_train)}")
    print(f"Churn distribution - Test: {np.bincount(y_test)}")

if __name__ == "__main__":
    main()
