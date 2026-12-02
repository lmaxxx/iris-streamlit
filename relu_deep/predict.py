from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
if not MODEL_PATH.exists():
    MODEL_PATH = Path("model.joblib")

model = joblib.load(MODEL_PATH)

SPECIES_MAP = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}


def predict(features):
    prediction = model.predict([features])[0]

    return SPECIES_MAP.get(prediction, str(prediction))
