# Pakistan Used Car Price Predictor (Lab 06)

FastAPI + HTML/JS web application predicting used car prices in Pakistan using Multiple Linear Regression.

## Setup & Model Generation

1. Place `pakistan_used_cars_clean.csv` in the project root folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train and save `model.joblib` & `model_meta.json`:
   ```bash
   python train_model.py
   ```
4. Test locally:
   ```bash
   uvicorn api.index:app --reload --port 8000
   ```

## Deploy on Vercel via GitHub

1. Make sure `model.joblib` and `model_meta.json` are generated and committed to your GitHub repo.
2. Go to [vercel.com](https://vercel.com), click **Add New Project**, and import your GitHub repository.
3. Keep default settings (`vercel.json` automatically configures FastAPI + static frontend) and click **Deploy**.
