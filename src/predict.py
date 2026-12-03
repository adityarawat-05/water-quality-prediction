import argparse
import joblib
import pandas as pd


FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


def predict(model_path, values):
    model = joblib.load(model_path)
    sample = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(sample)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(sample)[0, prediction])
    return prediction, probability


def parse_args():
    parser = argparse.ArgumentParser(description="Predict water potability")
    for feature in FEATURES:
        parser.add_argument(feature, type=float)
    parser.add_argument(
        "--model",
        default="models/best_model.pkl",
        help="Path to a saved pipeline",
    )
    return parser, parser.parse_args()


if __name__ == "__main__":
    parser, args = parse_args()
    values = [getattr(args, feature) for feature in FEATURES]
    prediction, probability = predict(args.model, values)
    label = "Potable" if prediction == 1 else "Non-potable"
    print(f"Prediction: {prediction} ({label})")
    if probability is not None:
        print(f"Probability: {probability:.4f}")
