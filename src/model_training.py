from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier


def load_cleaned_dataset() -> pd.DataFrame:
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "cleaned_churn_data.csv"
    return pd.read_csv(dataset_path)


def build_preprocessing_pipeline(categorical_features: list[str], numeric_features: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": None,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def train_and_save_best_model() -> None:
    data = load_cleaned_dataset()
    if "churned" not in data.columns:
        raise ValueError("Target column 'churned' not found in cleaned dataset.")

    X = data.drop(columns=["customer_id", "first_name", "last_name", "churned", "join_date", "subscription_id"])
    y = data["churned"].astype(int)

    categorical_features = [col for col in X.columns if X[col].dtype == "object"]
    numeric_features = [col for col in X.columns if X[col].dtype in ["int64", "float64"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = build_preprocessing_pipeline(categorical_features, numeric_features)

    pipelines = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42, sampling_strategy="auto")),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42, sampling_strategy="auto")),
                ("classifier", DecisionTreeClassifier(random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42, sampling_strategy="auto")),
                ("classifier", RandomForestClassifier(n_estimators=160, random_state=42)),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42, sampling_strategy="auto")),
                ("classifier", XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)),
            ]
        ),
    }

    param_grid = {
        "logistic_regression": {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__penalty": ["l2"],
            "classifier__solver": ["lbfgs"],
        },
        "random_forest": {
            "classifier__n_estimators": [100, 150],
            "classifier__max_depth": [6, 10, None],
            "classifier__min_samples_split": [2, 5],
        },
        "xgboost": {
            "classifier__n_estimators": [80, 120],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1],
        },
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_model = None
    best_score = -1.0
    results = []

    for model_name, pipeline in pipelines.items():
        grid = GridSearchCV(
            pipeline,
            param_grid.get(model_name, {}),
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)
        metrics = evaluate_model(grid.best_estimator_, X_test, y_test)
        results.append((model_name, grid.best_score_, metrics, grid.best_params_, grid.best_estimator_))

        print(f"Model: {model_name}")
        print(f"  Best CV ROC-AUC: {grid.best_score_:.4f}")
        print(f"  Test Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Test Precision: {metrics['precision']:.4f}")
        print(f"  Test Recall: {metrics['recall']:.4f}")
        print(f"  Test F1: {metrics['f1']:.4f}")
        print(f"  Test ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  Best Params: {grid.best_params_}\n")

        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_model = grid.best_estimator_

    if best_model is None:
        raise RuntimeError("No best model obtained during training.")

    model_path = Path(__file__).resolve().parents[1] / "models" / "best_churn_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"Best model saved to {model_path}")

    feature_importances_path = Path(__file__).resolve().parents[1] / "models" / "feature_importances.csv"
    try:
        classifier = best_model.named_steps["classifier"]
        if hasattr(classifier, "feature_importances_"):
            feature_names = list(numeric_features)
            feature_names += list(best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features))
            importances = classifier.feature_importances_
            importance_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(by="importance", ascending=False)
            importance_df.to_csv(feature_importances_path, index=False)
            print(f"Feature importances saved to {feature_importances_path}")
    except Exception:
        print("Feature importance extraction skipped for this model.")
