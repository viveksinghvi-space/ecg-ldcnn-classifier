import os
from download_data import download_records
from preprocess_data import preprocess_data
from train_model import train_model
from evaluate_model import evaluate_model
from tensorflow.keras.models import load_model # type: ignore

def run_pipeline():
    print("\n============================")
    print(" ECG Classification Pipeline")
    print("============================\n")

    # Step 1: Download records (only if data dir is missing/empty)
    data_dir = "data"
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        download_records(dl_dir=data_dir)
    else:
        print(f"\nStep 1: Data already present in '{data_dir}', skipping download.")

    # Step 2: Preprocess data
    X, y = preprocess_data(data_dir=data_dir)

    # Step 3: Train model (or load if already exists)
    model_path = "models/ldcnn_model.h5"
    if os.path.exists(model_path):
        print(f"\nModel already exists at '{model_path}'. Loading saved model...")
        model = load_model(model_path)
        _, X_test, y_test = train_model(X, y, save_path=model_path)  # still do split
    else:
        model, X_test, y_test = train_model(X, y, save_path=model_path)

    # Step 4: Evaluate
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    run_pipeline()
