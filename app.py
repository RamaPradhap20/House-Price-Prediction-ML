import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 California House Price Prediction")
st.write("Five regression models compared on the California Housing dataset.")

@st.cache_resource
def train_models():
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target  # Units of $100,000

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.01)),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=18, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }

    results = []
    predictions_by_model = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        predictions_by_model[name] = predictions
        results.append({
            "Model": name,
            "R²": r2_score(y_test, predictions),
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        })

    return data, X, models, pd.DataFrame(results), y_test, predictions_by_model

with st.spinner("Training models... first run may take a little while."):
    data, X, models, results, y_test, predictions_by_model = train_models()
st.subheader("Model comparison")
st.dataframe(
    results.style.format({"R²": "{:.3f}", "MAE": "{:.3f}", "RMSE": "{:.3f}"}),
    use_container_width=True,
)
st.caption("Target and error values are measured in $100,000 units.")

best_row = results.loc[results["R²"].idxmax()]
st.success(f"Best model: {best_row['Model']} (R² = {best_row['R²']:.3f})")

st.subheader("Predict a house value")
st.write("Enter the home's area and location details. Dataset values are used as input ranges.")

with st.form("prediction_form"):
    columns = st.columns(4)
    values = {}
    for i, feature in enumerate(X.columns):
        values[feature] = columns[i % 4].number_input(
            feature,
            min_value=float(X[feature].min()),
            max_value=float(X[feature].max()),
            value=float(X[feature].median()),
            help=f"Typical dataset range: {X[feature].min():.2f} to {X[feature].max():.2f}",
        )
    selected_model = st.selectbox("Choose a model", list(models.keys()))
    submitted = st.form_submit_button("Predict price")

if submitted:
    input_data = pd.DataFrame([values])
    predicted_value = models[selected_model].predict(input_data)[0] * 100_000
    st.metric("Estimated median house value", f"${predicted_value:,.0f}")
st.subheader("Actual vs Predicted")

analysis_model = st.selectbox(
    "Choose a model to inspect",
    list(models.keys()),
    key="analysis_model",
)

actual = y_test.to_numpy()
predicted = predictions_by_model[analysis_model]

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(actual, predicted, alpha=0.25)

line_min = min(actual.min(), predicted.min())
line_max = max(actual.max(), predicted.max())
ax.plot([line_min, line_max], [line_min, line_max], "r--")

ax.set_xlabel("Actual price ($100k)")
ax.set_ylabel("Predicted price ($100k)")
ax.set_title(f"{analysis_model}: Actual vs Predicted")
st.pyplot(fig)

errors = predicted - actual

st.subheader("Prediction error analysis")
col1, col2, col3 = st.columns(3)
col1.metric("Mean error ($100k)", f"{errors.mean():.3f}")
col2.metric("Median absolute error ($100k)", f"{pd.Series(abs(errors)).median():.3f}")
col3.metric("Within $50k", f"{(abs(errors) <= 0.5).mean() * 100:.1f}%")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(errors, bins=40, color="teal", edgecolor="white")
ax.axvline(0, color="red", linestyle="--")
ax.set_xlabel("Error ($100k): predicted − actual")
ax.set_ylabel("Number of homes")
ax.set_title("Prediction error distribution")
st.pyplot(fig)
st.subheader("Feature importance")
forest = models["Random Forest"]
importance = pd.Series(forest.feature_importances_, index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
importance.plot(kind="barh", ax=ax, color="teal")
ax.set_xlabel("Importance")
ax.set_ylabel("Feature")
st.pyplot(fig)