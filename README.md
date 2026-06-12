# Customer Churn Prediction System

## 📌 Overview

Customer Churn Prediction is a Machine Learning project that helps businesses identify customers who are likely to discontinue using their services. By analyzing customer demographics, subscription details, usage behavior, complaints, and payment history, this system predicts customer churn and provides actionable insights for customer retention.

This project demonstrates a complete Data Science and Machine Learning workflow, from data preprocessing and exploratory analysis to model deployment through a web application.

---

## 🎯 Project Objectives

- Predict whether a customer is likely to churn.
- Analyze customer behavior and identify churn patterns.
- Compare multiple machine learning classification models.
- Improve customer retention through predictive analytics.
- Deploy the trained model using a user-friendly web interface.

---

## 🚀 Features

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Customer Behavior Analysis
- Machine Learning Model Training
- Model Evaluation & Comparison
- Customer Churn Prediction
- SQL Database Integration
- Streamlit/Flask Web Application
- Model Saving & Loading

---

## 🛠️ Technology Stack

### Programming Languages
- Python
- SQL

### Libraries & Frameworks
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SQLAlchemy
- Streamlit / Flask

### Database
- MySQL / PostgreSQL

### Development Environment
- Visual Studio Code (VS Code)

---

## 📊 Dataset Description

The dataset contains customer-related information such as:

| Feature | Description |
|----------|------------|
| Customer ID | Unique customer identifier |
| Age | Customer age |
| Gender | Customer gender |
| Plan Type | Subscription plan |
| Monthly Charges | Monthly service charges |
| Total Charges | Total amount paid |
| Tenure | Duration of service |
| Usage Statistics | Customer usage metrics |
| Complaints | Number of complaints |
| Payment History | Customer payment records |
| Churn | Target variable (Yes/No) |

---

## 🔄 Project Workflow

### 1. Data Collection
- Import customer data from SQL database.
- Merge tables using SQL JOIN operations.

### 2. Data Preprocessing
- Handle missing values.
- Remove duplicates.
- Encode categorical variables.
- Scale numerical features.
- Feature engineering.

### 3. Exploratory Data Analysis (EDA)
- Churn distribution analysis.
- Correlation heatmaps.
- Customer demographics analysis.
- Payment behavior analysis.
- Usage pattern analysis.

### 4. Machine Learning Model Development

Train and compare the following models:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

### 5. Model Evaluation

Evaluate models using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- ROC Curve

### 6. Deployment

Deploy the best-performing model using:

- Streamlit
- Flask

---

## 📁 Project Structure

```text
customer_churn_project/
│
├── database/
│   ├── schema.sql
│   ├── insert_data.sql
│   └── queries.sql
│
├── data/
│   └── customer_churn.csv
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── models/
│   └── churn_model.pkl
│
├── app/
│   └── app.py
│
├── requirements.txt
├── README.md
└── main.py
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🗄️ Database Setup

Create a database:

```sql
CREATE DATABASE customer_churn_db;
```

Run the SQL scripts available in the `database/` folder to create tables and insert sample records.

---

## ▶️ Running the Project

### Train the Model

```bash
python src/train_model.py
```

### Run Predictions

```bash
python src/predict.py
```

### Launch Streamlit Application

```bash
streamlit run app/app.py
```

---

## 📈 Model Evaluation Metrics

| Metric | Description |
|----------|------------|
| Accuracy | Overall prediction accuracy |
| Precision | Correct positive predictions |
| Recall | Ability to identify churn customers |
| F1-Score | Balance of Precision and Recall |
| ROC-AUC | Classification performance measure |

---

## 💡 Business Benefits

- Identify customers at risk of leaving.
- Improve customer retention strategies.
- Reduce revenue loss due to churn.
- Increase customer lifetime value.
- Support data-driven business decisions.

---

## 🔮 Future Enhancements

- Deep Learning Models
- Real-Time Prediction API
- Customer Segmentation
- SHAP Explainability
- Power BI / Tableau Dashboard
- Automated Model Retraining

---

## 👨‍💻 Author

**Your Name**

- GitHub: https://github.com/Naveenacj78
- LinkedIn: https://www.linkedin.com/in/naveena-c-j-6a55252a5

---

## 📜 License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute this project for educational and research purposes.
