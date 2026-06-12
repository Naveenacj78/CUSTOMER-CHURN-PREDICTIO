# Customer Churn Prediction System

This project implements a complete customer churn prediction pipeline using Python, SQL, machine learning, and a Streamlit web app.

## Project Structure

- `database/` - SQL schema and sample data scripts.
- `data/` - Data generation and data files.
- `notebooks/` - Exploratory data analysis notebooks.
- `src/` - Core ETL and model training code.
- `models/` - Saved model artifacts.
- `app/` - Streamlit application.
- `main.py` - Orchestrator for database setup, data processing, and model training.

## Setup

1. Create a virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate sample data and build the database:

```bash
python data/sample_data_generator.py
```

4. Run the training pipeline:

```bash
python main.py
```

5. Start the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

## Notes

- The project uses SQLAlchemy for database access and supports SQLite locally.
- The final best model is saved in `models/best_churn_model.joblib`.
- The Streamlit app loads the saved model and predicts churn probability.
