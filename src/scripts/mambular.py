
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score
from deeptab.models import MambularClassifier


def run_mambular_demo(
    data_path: Path = Path("data") / "car_data_preprocessed.csv",
    target_col: str = "is_target",
    max_epochs: int = 20,
    lr: float = 1e-3,
):
    """
    Minimal-Demo für MambularClassifier:
    """
    df = pd.read_csv(data_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 2) Define model
    model = MambularClassifier()

    # 3) Fit model
    print("Training MambularClassifier ...")
    model.fit(X, y, max_epochs=max_epochs, lr=lr)

    # 4) Predict + Accuracy
    preds = model.predict(X)
    acc = accuracy_score(y, preds)

    print(f"Train Accuracy: {acc:.4f}")