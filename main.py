from src.data_processing import build_dataset_and_save
from src.model_training import train_and_save_best_model


def main() -> None:
    """Run the complete churn prediction pipeline."""
    print("Starting data extraction and preparation...")
    build_dataset_and_save()

    print("Training machine learning models...")
    train_and_save_best_model()

    print("Pipeline complete. The best model is saved in models/best_churn_model.joblib")


if __name__ == "__main__":
    main()
