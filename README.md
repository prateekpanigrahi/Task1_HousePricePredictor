# Task 1 — House Price Predictor (Linear Regression)

Deliverables for **Maincrafts Technology — AI & Machine Learning Internship, Task 1**.

## Files in this submission

| File | What it is |
|---|---|
| `task1_ml_linear_regression.ipynb` | Main notebook — EDA, training, evaluation, plots |
| `Task1_Report.pdf` | 5-page written report summarizing EDA, model, metrics, improvement ideas |
| `house_price_model.pkl` | Saved trained model + scaler (created when you run the notebook) |
| `predict_price_app.py` | Bonus: small Streamlit UI to get live predictions from the saved model |
| `sample_data_fallback.csv` | Offline sample so the notebook still runs without internet |
| `requirements.txt` | Exact packages needed |

## 1. One-time setup

**Install VS Code extensions** (skip if using Jupyter directly instead of VS Code):
- **Python** (Microsoft) — `ms-python.python`
- **Jupyter** (Microsoft) — `ms-toolsai.jupyter`

**Create a virtual environment and install packages:**

```bash
python -m venv venv

# Activate it
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

`requirements.txt` contents:
```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
streamlit
```

## 2. Run the notebook

```bash
jupyter notebook task1_ml_linear_regression.ipynb
```
or open the `.ipynb` file directly in VS Code and click **Run All**.

The first code cell tries `sklearn.datasets.fetch_california_housing()`, which downloads the
real dataset the first time (needs internet) and caches it afterwards. If there's no internet,
it automatically falls back to `sample_data_fallback.csv` so the notebook still runs top to
bottom without errors.

Running the notebook regenerates `house_price_model.pkl` in this folder.

## 3. (Bonus) Run the prediction UI

```bash
streamlit run predict_price_app.py
```

This opens a browser tab with sliders for each feature and a live predicted price — a nice
thing to demo to your manager/team beyond just the notebook.

## 4. What to submit

Zip and submit (or share a repo/drive link with):
- `task1_ml_linear_regression.ipynb`
- `Task1_Report.pdf`
- `house_price_model.pkl` (optional, per the task brief)
- `predict_price_app.py` (optional bonus)

## Project Screenshots

### Project Title
![Project Title](images/Project Title.png)

### Data Visualization
![Model Results](images/Model Results.png)

### Model Results
![Correlation Heatmap](images/Correlation Heatmap.png)