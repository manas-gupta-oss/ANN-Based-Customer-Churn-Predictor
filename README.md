📊 ANN-Based Customer Churn Predictor

🔗 GitHub Repository:
👉 ANN-Based Customer Churn Predictor

🚀 Overview

Customer churn refers to when customers stop using a company's product or service. Predicting churn is crucial because retaining existing customers is more cost-effective than acquiring new ones .

This project builds an Artificial Neural Network (ANN) model to predict whether a customer is likely to churn based on historical data. It demonstrates a complete end-to-end machine learning pipeline, from data preprocessing to model evaluation.

🎯 Objective
Predict customer churn using deep learning
Help businesses identify at-risk customers
Enable data-driven decision-making for customer retention
🧠 Tech Stack
Programming Language: Python
Libraries:
NumPy, Pandas
Matplotlib, Seaborn
Scikit-learn
TensorFlow / Keras
📂 Project Structure
ANN-Based-Customer-Churn-Predictor/
│── data/                  # Dataset files
│── notebooks/             # Jupyter notebooks (EDA, training)
│── models/                # Saved model files
│── src/                   # Source code
│── requirements.txt       # Dependencies
│── README.md              # Project documentation
📊 Dataset

The dataset contains customer information such as:

Credit Score
Geography
Gender
Age
Tenure
Balance
Number of Products
Estimated Salary
Churn (Target Variable)
🔍 Workflow
1. Data Preprocessing
Handle missing values
Encode categorical variables
Feature scaling
2. Exploratory Data Analysis (EDA)
Distribution analysis
Correlation study
Feature importance
3. Model Building
Artificial Neural Network (ANN)
Multiple dense layers
Activation functions (ReLU, Sigmoid)
4. Model Training
Train-test split
Loss & accuracy monitoring
5. Model Evaluation
Accuracy score
Confusion matrix
Performance metrics
⚙️ Installation & Setup
1. Clone the repository
git clone https://github.com/manas-gupta-oss/ANN-Based-Customer-Churn-Predictor.git
cd ANN-Based-Customer-Churn-Predictor
2. Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
3. Install dependencies
pip install -r requirements.txt
▶️ Usage
Run Jupyter Notebook
jupyter notebook
Train Model
Open training notebook
Run all cells
Make Predictions
Use trained model to predict churn on new data
📈 Results
Achieved high accuracy in predicting customer churn
ANN model effectively captures non-linear relationships
Helps identify high-risk customers
🧩 Key Features

✔ End-to-end ML pipeline
✔ Deep Learning (ANN) implementation
✔ Data preprocessing + feature engineering
✔ Model evaluation & insights

🔥 Future Improvements
Hyperparameter tuning
Model deployment (Streamlit / Flask)
Use advanced models (XGBoost, LSTM)
Add real-time prediction API
