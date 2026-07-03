from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from uuid import uuid4
import json

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier


Outcome = Literal["home", "draw", "away"]


@dataclass
class Team:
    code: str
    name: str
    group: str
    confederation: str
    rating: int
    attack: int
    defense: int


class Match(BaseModel):
    id: str
    stage: str
    match_date: date
    home_code: str
    away_code: str
    home_score: int | None = None
    away_score: int | None = None


class ResultUpdate(BaseModel):
    home_score: int = Field(ge=0, le=20)
    away_score: int = Field(ge=0, le=20)


class PredictionRequest(BaseModel):
    home_code: str
    away_code: str


class Prediction(BaseModel):
    match_id: str | None = None
    home_code: str
    away_code: str
    home_win: float
    draw: float
    away_win: float
    favorite: str
    confidence: float


TEAMS: dict[str, Team] = {
    "ARG": Team("ARG", "Argentina", "A", "CONMEBOL", 2040, 91, 88),
    "FRA": Team("FRA", "France", "A", "UEFA", 2035, 92, 87),
    "BRA": Team("BRA", "Brazil", "B", "CONMEBOL", 1998, 90, 85),
    "ENG": Team("ENG", "England", "B", "UEFA", 1975, 88, 86),
    "ESP": Team("ESP", "Spain", "C", "UEFA", 1960, 87, 87),
    "GER": Team("GER", "Germany", "C", "UEFA", 1925, 86, 84),
    "POR": Team("POR", "Portugal", "D", "UEFA", 1912, 87, 82),
    "NED": Team("NED", "Netherlands", "D", "UEFA", 1905, 85, 84),
    "USA": Team("USA", "United States", "A", "CONCACAF", 1810, 78, 79),
    "MEX": Team("MEX", "Mexico", "B", "CONCACAF", 1795, 77, 78),
    "JPN": Team("JPN", "Japan", "C", "AFC", 1788, 79, 77),
    "MAR": Team("MAR", "Morocco", "D", "CAF", 1780, 76, 81),
    "URU": Team("URU", "Uruguay", "A", "CONMEBOL", 1860, 82, 81),
    "CRO": Team("CRO", "Croatia", "B", "UEFA", 1845, 81, 80),
    "SEN": Team("SEN", "Senegal", "C", "CAF", 1768, 76, 78),
    "KOR": Team("KOR", "South Korea", "D", "AFC", 1748, 75, 76),
}


DEFAULT_MATCHES: list[Match] = [
    Match(id="m1", stage="Group A", match_date=date(2026, 6, 11), home_code="ARG", away_code="USA"),
    Match(id="m2", stage="Group A", match_date=date(2026, 6, 12), home_code="FRA", away_code="URU"),
    Match(id="m3", stage="Group B", match_date=date(2026, 6, 13), home_code="BRA", away_code="MEX"),
    Match(id="m4", stage="Group B", match_date=date(2026, 6, 14), home_code="ENG", away_code="CRO"),
    Match(id="m5", stage="Group C", match_date=date(2026, 6, 15), home_code="ESP", away_code="JPN"),
    Match(id="m6", stage="Group C", match_date=date(2026, 6, 16), home_code="GER", away_code="SEN"),
    Match(id="m7", stage="Group D", match_date=date(2026, 6, 17), home_code="POR", away_code="MAR"),
    Match(id="m8", stage="Group D", match_date=date(2026, 6, 18), home_code="NED", away_code="KOR"),
    Match(id="m9", stage="Group A", match_date=date(2026, 6, 19), home_code="ARG", away_code="URU"),
    Match(id="m10", stage="Group A", match_date=date(2026, 6, 20), home_code="USA", away_code="FRA"),
    Match(id="m11", stage="Group B", match_date=date(2026, 6, 21), home_code="BRA", away_code="CRO"),
    Match(id="m12", stage="Group B", match_date=date(2026, 6, 22), home_code="MEX", away_code="ENG"),
]

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "matches_state.json"


def load_matches() -> list[Match]:
    if not DATA_PATH.exists():
        return [match.model_copy() for match in DEFAULT_MATCHES]
    try:
        raw_matches = json.loads(DATA_PATH.read_text())
        return [Match.model_validate(match) for match in raw_matches]
    except (OSError, ValueError):
        return [match.model_copy() for match in DEFAULT_MATCHES]


def save_matches() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps([match.model_dump(mode="json") for match in MATCHES], indent=2))


MATCHES: list[Match] = load_matches()


def outcome_from_score(home_score: int, away_score: int) -> Outcome:
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def completed_matches() -> list[Match]:
    return [m for m in MATCHES if m.home_score is not None and m.away_score is not None]


def team_form() -> dict[str, dict[str, float]]:
    form = defaultdict(lambda: {"played": 0, "points": 0, "goals_for": 0, "goals_against": 0, "form": 0.0})
    recent_points = defaultdict(list)

    for match in completed_matches():
        assert match.home_score is not None and match.away_score is not None
        home_points, away_points = (1, 1)
        if match.home_score > match.away_score:
            home_points, away_points = (3, 0)
        elif match.home_score < match.away_score:
            home_points, away_points = (0, 3)

        for code, goals_for, goals_against, points in (
            (match.home_code, match.home_score, match.away_score, home_points),
            (match.away_code, match.away_score, match.home_score, away_points),
        ):
            form[code]["played"] += 1
            form[code]["points"] += points
            form[code]["goals_for"] += goals_for
            form[code]["goals_against"] += goals_against
            recent_points[code].append(points)

    for code, points in recent_points.items():
        form[code]["form"] = sum(points[-5:]) / max(1, len(points[-5:]))
    return form


def features(home_code: str, away_code: str) -> list[float]:
    if home_code not in TEAMS or away_code not in TEAMS:
        raise HTTPException(status_code=404, detail="Unknown team code")

    home = TEAMS[home_code]
    away = TEAMS[away_code]
    form = team_form()
    home_form = form[home_code]
    away_form = form[away_code]
    return [
        home.rating - away.rating,
        home.attack - away.defense,
        away.attack - home.defense,
        home_form["form"] - away_form["form"],
        home_form["played"] - away_form["played"],
        1 if home.confederation == away.confederation else 0,
    ]


def synthetic_training_rows() -> tuple[list[list[float]], list[Outcome]]:
    rows: list[list[float]] = []
    labels: list[Outcome] = []
    rng = np.random.default_rng(2026)
    codes = list(TEAMS.keys())

    for home_code in codes:
        for away_code in codes:
            if home_code == away_code:
                continue
            base = features(home_code, away_code)
            rating_edge = base[0] / 260
            draw_strength = max(0.12, 0.34 - abs(base[0]) / 900)
            home_strength = 0.42 + rating_edge
            away_strength = 0.42 - rating_edge
            probs = np.array([home_strength, draw_strength, away_strength])
            probs = np.clip(probs, 0.05, None)
            probs = probs / probs.sum()

            for _ in range(3):
                noisy = [value + float(rng.normal(0, 0.18)) for value in base]
                rows.append(noisy)
                labels.append(rng.choice(["home", "draw", "away"], p=probs).item())

    return rows, labels


def training_data() -> tuple[list[list[float]], list[Outcome]]:
    rows, labels = synthetic_training_rows()
    for match in completed_matches():
        assert match.home_score is not None and match.away_score is not None
        rows.append(features(match.home_code, match.away_code))
        labels.append(outcome_from_score(match.home_score, match.away_score))
    return rows, labels


def train_model() -> RandomForestClassifier:
    rows, labels = training_data()
    model = RandomForestClassifier(
        class_weight="balanced",
        max_depth=7,
        min_samples_leaf=3,
        n_estimators=180,
        random_state=2026,
    )
    model.fit(rows, labels)
    return model


def predict(home_code: str, away_code: str, match_id: str | None = None) -> Prediction:
    model = train_model()
    probabilities = dict(zip(model.classes_, model.predict_proba([features(home_code, away_code)])[0]))
    home_win = round(float(probabilities.get("home", 0)), 3)
    draw = round(float(probabilities.get("draw", 0)), 3)
    away_win = round(float(probabilities.get("away", 0)), 3)
    favorite_outcome = max((("home", home_win), ("draw", draw), ("away", away_win)), key=lambda item: item[1])
    favorite = "Draw" if favorite_outcome[0] == "draw" else TEAMS[home_code if favorite_outcome[0] == "home" else away_code].name
    return Prediction(
        match_id=match_id,
        home_code=home_code,
        away_code=away_code,
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        favorite=favorite,
        confidence=favorite_outcome[1],
    )


def standings() -> list[dict[str, int | str]]:
    form = team_form()
    rows = []
    for team in TEAMS.values():
        stats = form[team.code]
        rows.append(
            {
                "code": team.code,
                "name": team.name,
                "group": team.group,
                "played": int(stats["played"]),
                "points": int(stats["points"]),
                "goals_for": int(stats["goals_for"]),
                "goals_against": int(stats["goals_against"]),
                "goal_difference": int(stats["goals_for"] - stats["goals_against"]),
            }
        )
    return sorted(rows, key=lambda row: (row["group"], -int(row["points"]), -int(row["goal_difference"]), str(row["name"])))


app = FastAPI(title="World Cup Predictor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/teams")
def get_teams() -> list[Team]:
    return sorted(TEAMS.values(), key=lambda team: team.name)


@app.get("/matches")
def get_matches() -> list[Match]:
    return MATCHES


@app.get("/standings")
def get_standings() -> list[dict[str, int | str]]:
    return standings()


@app.get("/predictions")
def get_predictions() -> list[Prediction]:
    return [
        predict(match.home_code, match.away_code, match.id)
        for match in MATCHES
        if match.home_score is None or match.away_score is None
    ]


@app.post("/predict")
def custom_prediction(request: PredictionRequest) -> Prediction:
    return predict(request.home_code, request.away_code)


@app.post("/matches/{match_id}/result")
def record_result(match_id: str, result: ResultUpdate) -> Match:
    for index, match in enumerate(MATCHES):
        if match.id == match_id:
            updated = match.model_copy(update={"home_score": result.home_score, "away_score": result.away_score})
            MATCHES[index] = updated
            save_matches()
            return updated
    raise HTTPException(status_code=404, detail="Match not found")


@app.post("/matches")
def add_match(match: PredictionRequest) -> Match:
    new_match = Match(
        id=f"m-{uuid4().hex[:8]}",
        stage="Custom",
        match_date=date.today(),
        home_code=match.home_code,
        away_code=match.away_code,
    )
    if new_match.home_code == new_match.away_code:
        raise HTTPException(status_code=400, detail="Choose two different teams")
    MATCHES.append(new_match)
    save_matches()
    return new_match
