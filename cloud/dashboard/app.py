"""
ReMotion - physiotherapist dashboard.

Shows every saved session: reps, deepest knee bend, left vs right gap and level,
with charts of progress over time.

Run from the ReMotion folder:  python -m cloud.dashboard.app
Then open http://127.0.0.1:5000 in your browser.
"""
from flask import Flask, render_template_string, request

from cloud.dashboard.charts import line_chart, stacked_bars
from cloud.upload import SESSIONS_DIR, load_local

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReMotion Dashboard</title>
<style>
  body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 0; background: #f5f6f8; color: #1d2433; }
  header { background: #1d2a4a; color: white; padding: 18px 28px; }
  header h1 { margin: 0; font-size: 22px; }
  header p { margin: 4px 0 0; opacity: .75; font-size: 14px; }
  main { max-width: 1100px; margin: 24px auto; padding: 0 16px; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; }
  .tile { background: white; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .tile .label { font-size: 13px; color: #6b7385; }
  .tile .value { font-size: 28px; font-weight: 600; margin-top: 4px; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-top: 18px; }
  .card { background: white; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .card h2 { font-size: 15px; margin: 0 0 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid #eceef2; }
  th { color: #6b7385; font-weight: 500; }
  .muted { color: #6b7385; }
  .empty { background: white; padding: 40px; border-radius: 10px; text-align: center; color: #6b7385; }
</style>
</head>
<body>
<header>
  <h1>ReMotion &middot; Physiotherapist Dashboard</h1>
  <p>Patient: {{ patient or "all" }} &middot; {{ sessions|length }} session(s) &middot; numbers only, no video stored</p>
</header>
<main>
{% if not sessions %}
  <div class="empty">No sessions yet. Play a game with <code>python -m experiments.play</code> and come back.</div>
{% else %}
  {% set last = sessions[-1] %}
  <div class="tiles">
    <div class="tile"><div class="label">Sessions</div><div class="value">{{ sessions|length }}</div></div>
    <div class="tile"><div class="label">Good reps (last session)</div><div class="value">{{ last.reps_correct }} / {{ last.reps_total }}</div></div>
    <div class="tile"><div class="label">Best knee bend (last)</div><div class="value">{{ last.best_depth if last.best_depth is not none else "–" }}&deg;</div></div>
    <div class="tile"><div class="label">Left vs right gap (last)</div><div class="value">{{ last.avg_symmetry_gap if last.avg_symmetry_gap is not none else "–" }}%</div></div>
  </div>

  <div class="charts">
    <div class="card"><h2>Deepest knee bend per session (lower is deeper)</h2>{{ charts.depth|safe }}</div>
    <div class="card"><h2>Left vs right gap per session (lower is better)</h2>{{ charts.sym|safe }}</div>
    <div class="card"><h2>Reps per session</h2>{{ charts.reps|safe }}</div>
  </div>

  <div class="card" style="margin-top:18px">
    <h2>All sessions</h2>
    <table>
      <tr><th>Date</th><th>Exercise</th><th>Good</th><th>Shallow</th><th>Cheat</th><th>Best bend</th><th>Gap</th><th>Level</th></tr>
      {% for s in sessions|reverse %}
      <tr><td>{{ s.date }}</td><td>{{ s.exercise }}</td><td>{{ s.reps_correct }}</td><td>{{ s.reps_incorrect }}</td>
          <td>{{ s.reps_cheat }}</td><td>{{ s.best_depth if s.best_depth is not none else "–" }}&deg;</td>
          <td>{{ s.avg_symmetry_gap if s.avg_symmetry_gap is not none else "–" }}%</td><td>{{ s.level or "–" }}</td></tr>
      {% endfor %}
    </table>
  </div>

{% endif %}
</main>
</body>
</html>
"""


def build_charts(sessions):
    """SVG charts for the dashboard (empty strings when there are no sessions)."""
    if not sessions:
        return {"depth": "", "sym": "", "reps": ""}
    labels = [s["date"][5:10] for s in sessions]          # "MM-DD"
    return {
        "depth": line_chart(labels, [s.get("best_depth") for s in sessions], "#3b6fd8",
                            "Deepest knee bend per session", "°"),
        "sym": line_chart(labels, [s.get("avg_symmetry_gap") for s in sessions], "#d8743b",
                          "Left vs right gap per session", "%"),
        "reps": stacked_bars(labels, [
            ("Good", [s["reps_correct"] for s in sessions], "#3fae6a"),
            ("Shallow", [s["reps_incorrect"] for s in sessions], "#e0a23b"),
            ("Cheat", [s["reps_cheat"] for s in sessions], "#d84a4a")], "Reps per session"),
    }


def create_app(folder=SESSIONS_DIR):
    app = Flask(__name__)

    @app.route("/")
    def index():
        patient = request.args.get("patient")
        sessions = load_local(folder, patient)
        return render_template_string(PAGE, sessions=sessions, patient=patient,
                                      charts=build_charts(sessions))

    return app


if __name__ == "__main__":
    create_app().run(debug=False)
