import pickle
import unittest
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


class PredictionTest(unittest.TestCase):
    def test_each_page_predicts_a_dataset_row(self):
        cases = (
            ("Diabetes Prediction", "Diabetes/diabetes.csv", "Diabetes/diabetes_model.sav",
             ["Outcome"], "The person is diabetic", "The person is not diabetic"),
            ("Heart Disease Prediction", "Heart/heart.csv", "Heart/heart_disease_model.sav",
             ["target"], "The person is having heart disease", "The person does not have any heart disease"),
            ("Parkinsons Prediction", "Parkinsons/parkinsons.csv", "Parkinsons/parkinsons_model.sav",
             ["name", "status"], "The person has Parkinson's disease", "The person does not have Parkinson's disease"),
        )
        for page, dataset, model_file, excluded, positive, negative in cases:
            with self.subTest(page=page):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                self.assertFalse(app.exception)
                app.sidebar.selectbox[0].set_value(page).run()
                self.assertFalse(app.exception)
                features = pd.read_csv(ROOT / dataset).drop(columns=excluded)
                sample = features.iloc[[1]] if page == "Diabetes Prediction" else features.iloc[[0]]
                row = sample.to_dict("records")[0]
                widgets = {
                    widget.key: widget
                    for widget in (*app.number_input, *app.selectbox)
                    if widget.key is not None
                }
                self.assertEqual(widgets.keys(), set(features.columns))
                for key, widget in widgets.items():
                    widget.set_value(type(widget.value)(row[key]))
                with (ROOT / model_file).open("rb") as file:
                    model = pickle.load(file)
                if page == "Diabetes Prediction":
                    sample = StandardScaler().fit(features).transform(sample)
                else:
                    self.assertEqual(list(model.feature_names_in_), list(features.columns))
                expected = positive if model.predict(sample)[0] == 1 else negative
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.success[0].value, expected)
