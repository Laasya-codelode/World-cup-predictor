# World Cup Predictor

A full-stack dashboard for predicting World Cup match outcomes, recording results, tracking standings, and retraining probabilities as games are played.

## Stack

- FastAPI backend
- scikit-learn multinomial logistic regression model
- React dashboard with Vite

## Run locally

Start the API:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Start the dashboard in a second terminal:

```bash
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## What it does

- Shows upcoming fixtures and win/draw/loss probabilities
- Saves match results through the API
- Recomputes team form, standings, and model predictions after each result
- Supports custom team-vs-team scenario predictions

The included dataset is seeded demo data for a compact tournament field. Replace `TEAMS` and `MATCHES` in `backend/app/main.py` with live or official tournament data when connecting it to a production feed.
