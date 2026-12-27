<img src="docs/banner.webp" alt="Multiple Disease Prediction banner">

# Multiple Disease Prediction

A Streamlit learning project that runs saved scikit-learn classifiers for diabetes, heart disease, and Parkinson's disease. It is not medical advice.

![Diabetes page with one sample row filled in and its prediction](docs/diabetes.webp)

## Features

- Choose a model from the sidebar and enter the measurements it expects.
- See the model's predicted class without retraining it.
- Open the home page even when the optional animation is unavailable.

## How it works

Each form passes inputs in the order used for training. The diabetes form recreates the scaler from the training notebook and applies it before prediction. The other models use the inputs directly.

## Run it

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed in the terminal. To try all three forms with sample rows, run `.venv/bin/python -m unittest -v test_app`.

## Project structure

- `app.py`: Streamlit forms, preprocessing, and inference.
- `Diabetes/`, `Heart/`, and `Parkinsons/`: CSVs, training notebooks, and saved classifiers.

## Limits

The models are for learning and have not been validated for medical use. The heart model was saved with scikit-learn 1.2.1; the other two were saved with 1.2.2. The shared 1.2.2 environment loads all three, with a version warning for the heart model. Only load trusted pickle files.

## Credits

The notebooks link to the [Pima diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), [heart disease](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), and [Parkinson's](https://www.kaggle.com/datasets/thecansin/parkinsons-data-set) datasets on Kaggle.
