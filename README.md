# California House Price Prediction

A Streamlit dashboard that compares five regression models on scikit-learn's California Housing dataset and predicts a median house value from user-selected features.

## Features

- Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting comparison
- R², MAE, and RMSE evaluation metrics
- Interactive house price prediction form
- Actual-versus-predicted chart and prediction error analysis
- Random Forest feature importance chart

The dataset target and error metrics are expressed in units of $100,000. The app converts a submitted prediction to dollars for display. The California Housing dataset is fetched by scikit-learn when the app first runs, so the hosting environment needs internet access on its first launch.

## Run locally

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and launch the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository. Include `app.py`, `requirements.txt`, and this README. Do not upload `.venv`.
2. In Streamlit Community Cloud, create an app from that repository.
3. Choose the repository's branch and set the app file to `app.py`.
4. Deploy. The app will install dependencies from `requirements.txt`.
