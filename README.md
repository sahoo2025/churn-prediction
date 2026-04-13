# Customer Churn Prediction Machine Learning Project

🎯 **Project Objective**: Build a machine learning model that predicts whether a customer will churn (leave) or stay, using historical customer data.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [API Documentation](#api-documentation)
- [Key Insights](#key-insights)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Project Overview

This project implements a complete machine learning pipeline for customer churn prediction in a telecommunications company. The system includes:

- **Data Generation**: Synthetic telecom customer dataset generation
- **Data Preprocessing**: Complete data cleaning and feature engineering
- **Model Training**: Multiple ML algorithms with automatic model selection
- **Model Evaluation**: Comprehensive metrics and visualizations
- **Prediction System**: Command-line and API-based prediction interfaces
- **Analysis Notebook**: Exploratory data analysis and insights

## 🛠️ Technologies Used

- **Python 3.8+**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **Matplotlib & Seaborn**: Data visualization
- **Flask**: REST API development
- **Joblib**: Model serialization
- **Jupyter**: Interactive analysis notebooks
- **XGBoost**: Gradient boosting algorithm (optional)

## 📁 Project Structure

```
churn-prediction-ml/
│
├── data/
│   ├── churn.csv                 # Generated dataset
│   └── generate_dataset.py       # Dataset generation script
│
├── src/
│   ├── data_preprocessing.py     # Data cleaning and preprocessing
│   ├── train_model.py           # Model training with multiple algorithms
│   ├── evaluate_model.py        # Model evaluation and visualization
│   └── predict.py               # Prediction interface
│
├── models/
│   ├── churn_model.pkl          # Trained model
│   ├── preprocessor.pkl         # Data preprocessor
│   ├── model_metadata.pkl       # Model information
│   ├── X_train.npy              # Training features
│   ├── X_test.npy               # Test features
│   ├── y_train.npy              # Training labels
│   ├── y_test.npy               # Test labels
│   ├── confusion_matrix.png     # Confusion matrix visualization
│   ├── roc_curve.png            # ROC curve
│   ├── pr_curve.png             # Precision-Recall curve
│   └── feature_coefficients.png # Feature importance
│
├── app/
│   ├── app.py                   # Flask API server
│   └── test_api.py              # API testing script
│
├── notebooks/
│   └── analysis.ipynb           # Exploratory data analysis
│
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Clone or download the project**
   ```bash
   # If using git
   git clone <repository-url>
   cd churn-prediction-ml
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the dataset**
   ```bash
   cd data
   python generate_dataset.py
   cd ..
   ```

## 📖 Usage

### 1. Complete Pipeline (Recommended)

Run the entire pipeline from data preprocessing to model training:

```bash
# Step 1: Data preprocessing
python src/data_preprocessing.py

# Step 2: Model training
python src/train_model.py

# Step 3: Model evaluation
python src/evaluate_model.py
```

### 2. Individual Predictions

Make predictions for individual customers:

```bash
python src/predict.py
```

Options:
- **Option 1**: Use sample customer data
- **Option 2**: Interactive input
- **Option 3**: Batch prediction from CSV file

### 3. Exploratory Data Analysis

Open the Jupyter notebook for comprehensive analysis:

```bash
jupyter notebook notebooks/analysis.ipynb
```

### 4. REST API

Start the Flask API server:

```bash
cd app
python app.py
```

The API will be available at `http://localhost:5000`

### 5. API Testing

Test the API endpoints:

```bash
cd app
python test_api.py
```

## 📊 Model Performance

### Best Model: Logistic Regression

| Metric | Score |
|--------|-------|
| Accuracy | 0.6050 |
| Precision | 0.4649 |
| Recall | 0.5632 |
| F1 Score | 0.5093 |
| ROC AUC | 0.6167 |

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.6050 | 0.4649 | 0.5632 | 0.5093 | 0.6167 |
| Random Forest | 0.6630 | 0.5646 | 0.3242 | 0.4119 | 0.6130 |
| Decision Tree | 0.5740 | 0.4134 | 0.4066 | 0.4100 | 0.5493 |

## 🔌 API Documentation

### Base URL
```
http://localhost:5000
```

### Endpoints

#### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "Logistic Regression"
}
```

#### 2. Model Information
```http
GET /model_info
```

**Response:**
```json
{
  "model_name": "Logistic Regression",
  "best_score": 0.5093,
  "feature_count": 19,
  "features": ["gender", "SeniorCitizen", ...]
}
```

#### 3. Single Prediction
```http
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "Yes",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.50,
  "TotalCharges": 906.00
}
```

**Response:**
```json
{
  "prediction": "Yes",
  "churn_probability": 0.6067,
  "confidence": 0.6067,
  "probabilities": {
    "no_churn": 0.3933,
    "churn": 0.6067
  },
  "model_used": "Logistic Regression",
  "customer_data": {...}
}
```

#### 4. Batch Prediction
```http
POST /predict_batch
Content-Type: application/json
```

**Request Body:**
```json
{
  "customers": [
    {...customer_data_1...},
    {...customer_data_2...}
  ]
}
```

#### 5. Sample Customer Data
```http
GET /sample_customer
```

Returns a sample customer data structure for testing.

## 📈 Key Insights

### High Churn Risk Factors:
- **Month-to-month contracts**: Customers with monthly contracts have the highest churn rate
- **Fiber optic internet service**: Higher churn compared to DSL and no internet
- **Electronic check payment method**: Customers paying by electronic check churn more frequently
- **Short tenure**: Customers with less than 12 months have higher churn rates
- **High monthly charges**: Customers paying over $90/month are more likely to churn

### Low Churn Risk Factors:
- **Long-term contracts**: 1-2 year contracts significantly reduce churn
- **Long tenure**: Customers with >48 months are most stable
- **Automatic payment methods**: Bank transfers and credit cards show lower churn
- **Service bundles**: Customers with multiple services tend to stay longer
- **Tech support subscription**: Having tech support reduces churn

### Business Recommendations:
1. **Offer incentives for long-term contracts**
2. **Provide better support for fiber optic customers**
3. **Promote automatic payment methods**
4. **Focus retention efforts on new customers (first 12 months)**
5. **Create service bundles to increase customer value**

## 🧪 Dataset Features

The synthetic dataset includes the following features:

### Customer Demographics
- `customerID`: Unique customer identifier
- `gender`: Male/Female
- `SeniorCitizen`: 0/1 (Yes/No)
- `Partner`: Yes/No
- `Dependents`: Yes/No

### Service Information
- `tenure`: Number of months with the company
- `PhoneService`: Yes/No
- `MultipleLines`: Yes/No/No phone service
- `InternetService`: DSL/Fiber optic/No
- `OnlineSecurity`: Yes/No/No internet service
- `OnlineBackup`: Yes/No/No internet service
- `DeviceProtection`: Yes/No/No internet service
- `TechSupport`: Yes/No/No internet service
- `StreamingTV`: Yes/No/No internet service
- `StreamingMovies`: Yes/No/No internet service

### Contract and Billing
- `Contract`: Month-to-month/One year/Two year
- `PaperlessBilling`: Yes/No
- `PaymentMethod`: Electronic check/Mailed check/Bank transfer/Credit card
- `MonthlyCharges`: Monthly charges in USD
- `TotalCharges`: Total charges to date

### Target Variable
- `Churn`: Yes/No (target variable for prediction)

## 📝 Additional Notes

### Model Limitations
- The model has moderate performance (F1 Score: 0.51)
- More feature engineering could improve performance
- Class imbalance handling could be optimized
- Hyperparameter tuning was basic and could be enhanced

### Potential Improvements
1. **Feature Engineering**: Create new features like tenure groups, service bundles
2. **Advanced Models**: Try ensemble methods, neural networks
3. **Hyperparameter Tuning**: Use GridSearchCV or RandomizedSearchCV
4. **Cross-validation**: Implement k-fold cross-validation
5. **Advanced Preprocessing**: Handle class imbalance with SMOTE
6. **Real Data**: Replace synthetic data with real customer data

### Production Considerations
- Model monitoring and retraining schedule
- A/B testing for model deployment
- Feature drift detection
- API authentication and rate limiting
- Logging and monitoring

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

For questions or suggestions, please open an issue in the repository.

---

**Note**: This project is designed for educational and portfolio purposes. The synthetic dataset may not reflect real-world patterns accurately. For production use, replace with real customer data and implement proper data governance practices.
