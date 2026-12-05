

import webview
import joblib
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
model_data = joblib.load(BASE_DIR / "best_nba_model.joblib")

model = model_data["model"]
features = model_data["features"]


class Api:

    def predict(self, stats):
        print("Received statistics:", stats)

        # Arrange inputs in the correct feature order
        input_data = pd.DataFrame(
            [[float(stats[feature]) for feature in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]
        print("Prediction from model:", prediction)
        return int(prediction)


window = webview.create_window(
    title="NBA Win Predictor",
    url=(BASE_DIR / "index.html").as_uri(),
    width=1200,
    height=800,
    min_size=(800, 600),
    resizable=True,
    background_color="#000000",
    js_api=Api()
)

webview.start()

