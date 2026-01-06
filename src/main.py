import os
import pandas as pd

from data_preprocessing import load_and_clean_data
from feature_engineering import encode_features
from model_training import train_model
from evaluation import evaluate_model


def main():
    print("🎬 CODSOFT TASK 2: MOVIE RATING PREDICTION\n")

    # Dataset path
    data_path = os.path.join("data", "IMDb Movies India.csv")

    # Load & clean data
    df = load_and_clean_data(data_path)
    print("✅ Data loaded and cleaned")

    # Feature engineering
    X, y = encode_features(df)
    print("✅ Feature encoding completed")

    # Train model
    model, X_test, y_test = train_model(X, y)
    print("✅ Model training completed")

    # Evaluate model
    rmse, r2, predictions = evaluate_model(model, X_test, y_test)

    print("\n📊 MODEL PERFORMANCE")
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.2f}")

    # ================= SAVE RESULTS =================
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    rows = []
    for actual, predicted in zip(y_test, predictions):
        rows.append({
            "Actual Rating": float(actual),
            "Predicted Rating": float(predicted)
        })

    predictions_df = pd.DataFrame(rows)

    predictions_df.to_csv(
        os.path.join(results_dir, "sample_predictions.csv"),
        index=False,
        encoding="utf-8"
    )

    with open(os.path.join(results_dir, "model_performance.txt"), "w") as f:
        f.write(f"RMSE: {rmse:.2f}\n")
        f.write(f"R2 Score: {r2:.2f}\n")

    print("\n✅ Results saved successfully")
    print("🎉 Task 2 completed successfully!")
    # ===============================================


if __name__ == "__main__":
    main()

