import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function pct(value) {
  return `${Math.round(value * 100)}%`;
}

function teamName(teams, code) {
  return teams.find((team) => team.code === code)?.name || code;
}

function OutcomeBars({ prediction, homeName, awayName }) {
  const rows = [
    ["Home", homeName, prediction.home_win],
    ["Draw", "Draw", prediction.draw],
    ["Away", awayName, prediction.away_win],
  ];

  return (
    <div className="bars">
      {rows.map(([label, name, value]) => (
        <div className="barRow" key={label}>
          <div className="barLabel">
            <span>{name}</span>
            <strong>{pct(value)}</strong>
          </div>
          <div className="track">
            <div className={`fill fill${label}`} style={{ width: pct(value) }} />
          </div>
        </div>
      ))}
    </div>
  );
}

function MatchCard({ match, prediction, teams, onSave }) {
  const [homeScore, setHomeScore] = useState(match.home_score ?? "");
  const [awayScore, setAwayScore] = useState(match.away_score ?? "");
  const homeName = teamName(teams, match.home_code);
  const awayName = teamName(teams, match.away_code);

  useEffect(() => {
    setHomeScore(match.home_score ?? "");
    setAwayScore(match.away_score ?? "");
  }, [match.home_score, match.away_score]);

  return (
    <article className="matchCard">
      <div className="matchTop">
        <span className="stage">{match.stage}</span>
        <span className="date">{new Date(match.match_date).toLocaleDateString()}</span>
      </div>
      <div className="teamsLine">
        <span>{homeName}</span>
        <strong>vs</strong>
        <span>{awayName}</span>
      </div>
      {prediction ? (
        <OutcomeBars prediction={prediction} homeName={homeName} awayName={awayName} />
      ) : (
        <div className="finalScore">
          Final: {match.home_score} - {match.away_score}
        </div>
      )}
      <form
        className="scoreForm"
        onSubmit={(event) => {
          event.preventDefault();
          onSave(match.id, Number(homeScore), Number(awayScore));
        }}
      >
        <input
          aria-label={`${homeName} score`}
          min="0"
          type="number"
          value={homeScore}
          onChange={(event) => setHomeScore(event.target.value)}
        />
        <input
          aria-label={`${awayName} score`}
          min="0"
          type="number"
          value={awayScore}
          onChange={(event) => setAwayScore(event.target.value)}
        />
        <button type="submit" disabled={homeScore === "" || awayScore === ""}>
          Save
        </button>
      </form>
    </article>
  );
}

function App() {
  const [teams, setTeams] = useState([]);
  const [matches, setMatches] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [standings, setStandings] = useState([]);
  const [loading, setLoading] = useState(true);
  const [selectedHome, setSelectedHome] = useState("ARG");
  const [selectedAway, setSelectedAway] = useState("FRA");
  const [customPrediction, setCustomPrediction] = useState(null);

  async function loadData() {
    setLoading(true);
    const [teamsRes, matchesRes, predictionsRes, standingsRes] = await Promise.all([
      fetch(`${API_URL}/teams`),
      fetch(`${API_URL}/matches`),
      fetch(`${API_URL}/predictions`),
      fetch(`${API_URL}/standings`),
    ]);
    setTeams(await teamsRes.json());
    setMatches(await matchesRes.json());
    setPredictions(await predictionsRes.json());
    setStandings(await standingsRes.json());
    setLoading(false);
  }

  useEffect(() => {
    loadData();
  }, []);

  const predictionByMatch = useMemo(
    () => Object.fromEntries(predictions.map((prediction) => [prediction.match_id, prediction])),
    [predictions],
  );

  const completedCount = matches.filter((match) => match.home_score !== null).length;
  const favorite = predictions.toSorted((a, b) => b.confidence - a.confidence)[0];

  async function saveResult(matchId, homeScore, awayScore) {
    await fetch(`${API_URL}/matches/${matchId}/result`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ home_score: homeScore, away_score: awayScore }),
    });
    await loadData();
  }

  async function runCustomPrediction(event) {
    event.preventDefault();
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ home_code: selectedHome, away_code: selectedAway }),
    });
    setCustomPrediction(await response.json());
  }

  return (
    <main>
      <header className="appHeader">
        <div>
          <div className="eyebrow">
            World Cup Predictor
          </div>
          <h1>Live match probabilities that learn from every result.</h1>
        </div>
        <button className="ghostButton" onClick={loadData}>
          Refresh
        </button>
      </header>

      <section className="metrics">
        <div>
          <span>Fixtures</span>
          <strong>{matches.length}</strong>
        </div>
        <div>
          <span>Completed</span>
          <strong>{completedCount}</strong>
        </div>
        <div>
          <span>Open predictions</span>
          <strong>{predictions.length}</strong>
        </div>
        <div>
          <span>Strongest lean</span>
          <strong>{favorite ? pct(favorite.confidence) : "..."}</strong>
        </div>
      </section>

      <section className="grid">
        <div className="panel matchesPanel">
          <div className="panelHeader">
            <div>
              <h2>Matches</h2>
              <p>Enter scores to update standings and retrain the model.</p>
            </div>
          </div>
          <div className="matchGrid">
            {loading ? (
              <div className="empty">Loading predictions...</div>
            ) : (
              matches.map((match) => (
                <MatchCard
                  key={match.id}
                  match={match}
                  prediction={predictionByMatch[match.id]}
                  teams={teams}
                  onSave={saveResult}
                />
              ))
            )}
          </div>
        </div>

        <aside className="side">
          <section className="panel">
            <div className="panelHeader compact">
              <h2>Scenario</h2>
            </div>
            <form className="scenario" onSubmit={runCustomPrediction}>
              <select value={selectedHome} onChange={(event) => setSelectedHome(event.target.value)}>
                {teams.map((team) => (
                  <option key={team.code} value={team.code}>
                    {team.name}
                  </option>
                ))}
              </select>
              <select value={selectedAway} onChange={(event) => setSelectedAway(event.target.value)}>
                {teams.map((team) => (
                  <option key={team.code} value={team.code}>
                    {team.name}
                  </option>
                ))}
              </select>
              <button type="submit" disabled={selectedHome === selectedAway}>
                Predict
              </button>
            </form>
            {customPrediction && (
              <OutcomeBars
                prediction={customPrediction}
                homeName={teamName(teams, customPrediction.home_code)}
                awayName={teamName(teams, customPrediction.away_code)}
              />
            )}
          </section>

          <section className="panel">
            <div className="panelHeader compact">
              <h2>Standings</h2>
            </div>
            <div className="tableWrap">
              <table>
                <thead>
                  <tr>
                    <th>Team</th>
                    <th>GP</th>
                    <th>GD</th>
                    <th>Pts</th>
                  </tr>
                </thead>
                <tbody>
                  {standings.map((row) => (
                    <tr key={row.code}>
                      <td>
                        <span className="code">{row.code}</span>
                        {row.name}
                      </td>
                      <td>{row.played}</td>
                      <td>{row.goal_difference}</td>
                      <td>{row.points}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </aside>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
