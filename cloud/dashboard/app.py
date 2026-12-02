"""
ReMotion - physiotherapist dashboard.

Shows every saved session, grouped by exercise: reps, the exercise's best angle
(deepest knee bend for squats, highest arm raise for arm raises, ...), the left vs
right gap on that exercise's joint, and level, with charts of progress over time.
The Plans page lets the physiotherapist prescribe exercises for each patient
(saved to data/plans/, used by the game).

Run from the ReMotion folder:
    python -m cloud.dashboard.app                    # this computer only: http://127.0.0.1:5000
    python -m cloud.dashboard.app --host 0.0.0.0     # on the Pi: any laptop or phone on the
                                                     # same Wi-Fi opens http://remotion.local:5000
--host 0.0.0.0 has no login: anyone on that network can see the numbers and edit
plans, so use it on a home or demo network only.
"""
import argparse
import socket

from flask import Flask, redirect, render_template_string, request, url_for

from cloud.dashboard.charts import line_chart, stacked_bars
from cloud.session import exercise_labels
from cloud.upload import SESSIONS_DIR, load_local
from vision.angles import symmetry_index
from therapy.exercises import EXERCISES
from therapy.plan import (PLANS_DIR, SIDES, PatientPlan, PlanItem, goal_progress, list_plans,
                          load_plan, save_plan)

STYLE = """
  body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 0; background: #f5f6f8; color: #1d2433; }
  header { background: #1d2a4a; color: white; padding: 18px 28px; }
  header h1 { margin: 0; font-size: 22px; }
  header p { margin: 4px 0 0; opacity: .75; font-size: 14px; }
  nav { margin-top: 10px; font-size: 14px; }
  nav a { color: #cfe0ff; margin-right: 16px; text-decoration: none; }
  nav a:hover { text-decoration: underline; }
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
  .bar { background: #eceef2; border-radius: 6px; height: 10px; width: 140px; display: inline-block; vertical-align: middle; }
  .bar span { display: block; height: 10px; border-radius: 6px; background: #3fae6a; }
  .pill { font-size: 12px; padding: 2px 8px; border-radius: 10px; background: #eceef2; color: #6b7385; }
  .error { background: #fdecec; color: #a12626; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; }
  .ok { background: #e8f6ee; color: #1f6b3d; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; }
  input, select, textarea { font: inherit; padding: 6px 8px; border: 1px solid #cdd2dc; border-radius: 6px; }
  input[type=number] { width: 70px; }
  button { font: inherit; background: #1d2a4a; color: white; border: 0; padding: 9px 18px; border-radius: 8px; cursor: pointer; }
"""

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReMotion Dashboard</title>
<style>{{ style|safe }}</style>
</head>
<body>
<header>
  <h1>ReMotion &middot; Physiotherapist Dashboard</h1>
  <p>Patient: {{ patient or "all" }} &middot; {{ sessions|length }} session(s) &middot; numbers only, no video stored</p>
  <nav><a href="{{ url_for('index') }}">All patients</a>{% for p in patients %}<a href="{{ url_for('index', patient=p) }}">{{ p }}</a>{% endfor %}<a href="{{ url_for('plans') }}">Plans &rarr;</a></nav>
</header>
<main>
{% if plan %}
  <div class="card" style="margin-bottom:18px">
    <h2>Plan for {{ plan.patient }} <span class="pill">injured side: {{ plan.injured_side }}</span>
        <a href="{{ url_for('plans', patient=plan.patient) }}" style="font-size:13px;margin-left:8px">edit</a></h2>
    <table>
      <tr><th>Exercise</th><th>Sets x reps</th><th>Start &rarr; goal</th><th>Side</th><th>Best (last session)</th><th>Progress to goal</th></tr>
      {% for row in plan_rows %}
      <tr><td>{{ row.item.info.name }}{% if not row.item.info.ready %} <span class="pill">not available yet</span>{% endif %}</td>
          <td>{{ row.item.sets }} x {{ row.item.reps }}</td>
          <td>{{ row.item.start|round|int }}&deg; &rarr; {{ row.item.goal|round|int }}&deg;</td>
          <td>{{ row.item.side }}</td>
          <td>{{ row.best if row.best is not none else "–" }}{% if row.best is not none %}&deg;{% endif %}</td>
          <td>{% if row.progress is not none %}<span class="bar"><span style="width:{{ row.progress }}%"></span></span> {{ row.progress }}%{% else %}<span class="muted">no sessions yet</span>{% endif %}</td></tr>
      {% endfor %}
    </table>
    {% if plan.notes %}<p class="muted" style="margin:10px 0 0">Notes: {{ plan.notes }}</p>{% endif %}
  </div>
{% endif %}
{% if not sessions %}
  <div class="empty">No sessions yet. Play a game with <code>python -m experiments.play</code> and come back.</div>
{% else %}
  {% set last = sessions[-1] %}
  <div class="tiles">
    <div class="tile"><div class="label">Sessions</div><div class="value">{{ sessions|length }}</div></div>
    <div class="tile"><div class="label">Good reps (last session, {{ last.exercise_name }})</div><div class="value">{{ last.reps_correct }} / {{ last.reps_total }}</div></div>
  </div>

  {% for g in groups %}
  <h2 style="margin:26px 0 10px;font-size:19px">{{ g.name }} <span class="pill">{{ g.sessions|length }} session(s)</span></h2>
  <div class="tiles">
    <div class="tile"><div class="label">{{ g.best_label }} (last){% if g.better_note %} &middot; {{ g.better_note }}{% endif %}</div>
      <div class="value">{{ g.last.best_depth if g.last.best_depth is not none else "–" }}{% if g.last.best_depth is not none %}&deg;{% endif %}</div></div>
    <div class="tile"><div class="label">Left vs right {{ g.joint }} gap (last session)</div>
      <div class="value">{{ g.last.avg_symmetry_gap if g.last.avg_symmetry_gap is not none else "–" }}{% if g.last.avg_symmetry_gap is not none %}%{% endif %}</div>
      {% if g.last.avg_symmetry_gap is none and g.one_side %}<div class="muted" style="font-size:12px">one side at a time</div>{% endif %}</div>
    {% if g.side_gap %}
    <div class="tile"><div class="label">Left vs right {{ g.joint }} gap (latest left vs right session)</div>
      <div class="value">{{ g.side_gap.gap }}%</div>
      <div class="muted" style="font-size:12px">left {{ g.side_gap.left }}&deg; &middot; right {{ g.side_gap.right }}&deg;</div></div>
    {% endif %}
  </div>
  <div class="charts">
    <div class="card"><h2>{{ g.best_label }} per session{% if g.better_note %} ({{ g.better_note }}){% endif %}</h2>{{ g.charts.best|safe }}</div>
    <div class="card"><h2>Left vs right {{ g.joint }} gap per session (lower is better)</h2>{{ g.charts.sym|safe }}</div>
    <div class="card"><h2>{{ g.name }}: reps per session</h2>{{ g.charts.reps|safe }}</div>
  </div>
  {% endfor %}

  <div class="card" style="margin-top:18px">
    <h2>All sessions</h2>
    <table>
      <tr><th>Date</th><th>Exercise</th><th>Side</th><th>Good</th><th>Not far enough</th><th>Form</th><th>Cheat</th><th>Best angle</th><th>L/R gap</th><th>Level</th></tr>
      {% for s in sessions|reverse %}
      <tr><td>{{ s.date }}</td><td>{{ s.exercise_name }}</td><td>{{ s.side or "both" }}</td><td>{{ s.reps_correct }}</td><td>{{ s.reps_incorrect }}</td>
          <td>{{ s.reps_form or 0 }}</td><td>{{ s.reps_cheat }}</td>
          <td>{% if s.best_depth is not none %}{{ s.best_depth }}&deg; <span class="muted">{{ s.short_angle }}</span>{% else %}–{% endif %}</td>
          <td>{% if s.avg_symmetry_gap is not none %}{{ s.avg_symmetry_gap }}% <span class="muted">{{ s.short_angle }}</span>{% else %}–{% endif %}</td>
          <td>{{ s.level or "–" }}</td></tr>
      {% endfor %}
    </table>
  </div>

{% endif %}
</main>
</body>
</html>
"""


def with_labels(session):
    """A session plus its exercise's names (older summaries did not store them)."""
    labels = exercise_labels(session.get("exercise", ""))
    out = dict(session)
    out.setdefault("best_label", labels["best_label"])
    out.setdefault("better_note", labels["better_note"])
    out["exercise_name"] = labels["name"]
    out["short_angle"] = session.get("symmetry_joint") or labels["short_angle"]
    out.setdefault("side", "both")
    return out


def side_gap(sessions):
    """
    For exercises done one side at a time: symmetry index between the latest left
    session and the latest right session (best good rep of each). None if either is missing.
    """
    best = {}
    for s in sessions:                                   # oldest -> newest, so the latest wins
        if s.get("side") in ("left", "right") and s.get("best_depth") is not None:
            best[s["side"]] = s["best_depth"]
    if "left" not in best or "right" not in best:
        return None
    return {"left": best["left"], "right": best["right"],
            "gap": round(symmetry_index(best["left"], best["right"]), 1)}


def build_charts(sessions, best_label="Best angle", joint="joint"):
    """SVG charts for one exercise's sessions (empty strings when there are none)."""
    if not sessions:
        return {"best": "", "sym": "", "reps": ""}
    labels = [s["date"][5:10] for s in sessions]          # "MM-DD"
    return {
        "best": line_chart(labels, [s.get("best_depth") for s in sessions], "#3b6fd8",
                           f"{best_label} per session", "°"),
        "sym": line_chart(labels, [s.get("avg_symmetry_gap") for s in sessions], "#d8743b",
                          f"Left vs right {joint} gap per session", "%"),
        "reps": stacked_bars(labels, [
            ("Good", [s["reps_correct"] for s in sessions], "#3fae6a"),
            ("Not far enough", [s["reps_incorrect"] for s in sessions], "#e0a23b"),
            ("Form / cheat", [s["reps_cheat"] + (s.get("reps_form") or 0) for s in sessions], "#d84a4a")],
            "Reps per session"),
    }


def exercise_groups(sessions):
    """Sessions split by exercise, each with its own labels, charts and side-vs-side gap."""
    groups = {}
    for s in sessions:
        groups.setdefault(s.get("exercise", ""), []).append(s)
    out = []
    for key, items in groups.items():
        labels = exercise_labels(key)
        out.append({"key": key, "name": labels["name"], "best_label": labels["best_label"],
                    "better_note": labels["better_note"], "joint": labels["short_angle"],
                    "one_side": labels["one_side"], "sessions": items, "last": items[-1],
                    "charts": build_charts(items, labels["best_label"], labels["short_angle"]),
                    "side_gap": side_gap(items)})
    return out


PLANS_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReMotion Plans</title>
<style>{{ style|safe }}</style>
</head>
<body>
<header>
  <h1>ReMotion &middot; Patient Plans</h1>
  <p>The physiotherapist chooses the exercises; ReMotion follows the plan and reports back.</p>
  <nav><a href="{{ url_for('index') }}">&larr; Dashboard</a></nav>
</header>
<main>
  {% if error %}<div class="error">{{ error }}</div>{% endif %}
  {% if saved %}<div class="ok">Plan for {{ saved }} saved. The patient runs it with:
     <code>python -m experiments.play --plan {{ saved }}</code></div>{% endif %}

  <div class="card">
    <h2>{{ "Edit" if form.patient else "New" }} plan</h2>
    <form method="post" action="{{ url_for('plans') }}">
      <p><label>Patient <input name="patient" value="{{ form.patient }}" required></label>
         &nbsp; <label>Injured side
           <select name="injured_side">{% for s in ["none", "left", "right"] %}
             <option {% if form.injured_side == s %}selected{% endif %}>{{ s }}</option>{% endfor %}
           </select></label></p>
      <table>
        <tr><th>Use</th><th>Exercise</th><th>Sets</th><th>Reps</th><th>Start &deg;</th><th>Goal &deg;</th><th>Side</th><th>Rest s</th></tr>
        {% for ex in exercises %}{% set row = form.rows[ex.key] %}
        <tr><td><input type="checkbox" name="{{ ex.key }}_on" {% if row.on %}checked{% endif %}></td>
            <td>{{ ex.name }} <span class="muted">({{ ex.body_part }}{% if not ex.ready %}, not available yet{% endif %})</span>
                <br><span class="muted" style="font-size:12px">correct: {{ ex.correct }} &middot; cheat: {{ ex.cheat }}</span></td>
            <td><input type="number" name="{{ ex.key }}_sets" min="1" max="10" value="{{ row.sets }}"></td>
            <td><input type="number" name="{{ ex.key }}_reps" min="1" max="50" value="{{ row.reps }}"></td>
            <td><input type="number" name="{{ ex.key }}_start" step="1" value="{{ row.start|round|int }}"></td>
            <td><input type="number" name="{{ ex.key }}_goal" step="1" value="{{ row.goal|round|int }}"></td>
            <td><select name="{{ ex.key }}_side">{% for s in sides %}<option {% if row.side == s %}selected{% endif %}>{{ s }}</option>{% endfor %}</select></td>
            <td><input type="number" name="{{ ex.key }}_rest" min="0" max="300" value="{{ row.rest }}"></td></tr>
        {% endfor %}
      </table>
      <p><label>Notes<br><textarea name="notes" rows="2" cols="60">{{ form.notes }}</textarea></label></p>
      <button type="submit">Save plan</button>
    </form>
  </div>

  <div class="card" style="margin-top:18px">
    <h2>Saved plans</h2>
    {% if not plans %}<p class="muted">No plans yet.</p>{% else %}
    <table>
      <tr><th>Patient</th><th>Injured side</th><th>Exercises</th><th>Created</th><th></th></tr>
      {% for p in plans %}
      <tr><td><a href="{{ url_for('index', patient=p.patient) }}">{{ p.patient }}</a></td><td>{{ p.injured_side }}</td>
          <td>{% for i in p.items %}{{ i.info.name }} {{ i.sets }}x{{ i.reps }}{% if not loop.last %}, {% endif %}{% endfor %}</td>
          <td>{{ p.created }}</td><td><a href="{{ url_for('plans', patient=p.patient) }}">edit</a></td></tr>
      {% endfor %}
    </table>{% endif %}
  </div>
</main>
</body>
</html>
"""


def blank_form(plan=None):
    """Form values: defaults from the library, overwritten by an existing plan."""
    rows = {k: {"on": False, "sets": 2, "reps": 10, "start": e.default_start, "goal": e.default_goal,
                "side": "both", "rest": 30} for k, e in EXERCISES.items()}
    form = {"patient": "", "injured_side": "none", "notes": "", "rows": rows}
    if plan:
        form.update(patient=plan.patient, injured_side=plan.injured_side, notes=plan.notes)
        for i in plan.items:
            rows[i.exercise] = {"on": True, "sets": i.sets, "reps": i.reps, "start": i.start,
                                "goal": i.goal, "side": i.side, "rest": i.rest_s}
    return form


def plan_from_form(f):
    """Build a PatientPlan from the submitted form (raises ValueError with a readable message)."""
    patient = f.get("patient", "").strip()
    if not patient:
        raise ValueError("Please enter the patient's name.")
    items = []
    for key, ex in EXERCISES.items():
        if not f.get(f"{key}_on"):
            continue
        try:
            items.append(PlanItem(key, sets=int(f[f"{key}_sets"]), reps=int(f[f"{key}_reps"]),
                                  start=float(f[f"{key}_start"]), goal=float(f[f"{key}_goal"]),
                                  side=f.get(f"{key}_side", "both"),
                                  rest_s=int(f.get(f"{key}_rest", 30))))
        except (KeyError, ValueError) as err:
            raise ValueError(f"{ex.name}: {err}") from None
    if not items:
        raise ValueError("Choose at least one exercise.")
    return PatientPlan(patient, items, injured_side=f.get("injured_side", "none"),
                       notes=f.get("notes", "").strip())


def form_from_request(f):
    """Keep what the physio typed when the form has an error."""
    form = blank_form()
    form.update(patient=f.get("patient", ""), injured_side=f.get("injured_side", "none"),
                notes=f.get("notes", ""))
    for key in EXERCISES:
        row = form["rows"][key]
        row["on"] = bool(f.get(f"{key}_on"))
        for name, cast in (("sets", int), ("reps", int), ("start", float), ("goal", float),
                           ("rest", int)):
            try:
                row[name] = cast(f.get(f"{key}_{name}", row[name]))
            except ValueError:
                pass
        row["side"] = f.get(f"{key}_side", row["side"])
    return form


def plan_rows(plan, sessions):
    """Each plan exercise with its best angle in the last session and progress to the goal."""
    rows = []
    for item in plan.items:
        done = [s for s in sessions if s.get("exercise") == item.exercise]
        best = done[-1].get("best_depth") if done else None
        rows.append({"item": item, "best": best, "progress": goal_progress(item, best)})
    return rows


def create_app(folder=SESSIONS_DIR, plans_folder=PLANS_DIR):
    app = Flask(__name__)

    def patient_names():
        """One entry per patient, even if the name was typed with different capitals."""
        names = {}
        for name in [p.patient for p in list_plans(plans_folder)] + \
                    [s.get("patient", "") for s in load_local(folder)]:
            names.setdefault(name.strip().lower(), name.strip())
        return sorted(names.values(), key=str.lower)

    @app.route("/")
    def index():
        patient = request.args.get("patient")
        sessions = [with_labels(s) for s in load_local(folder, patient)]
        plan = None
        if patient:
            try:
                plan = load_plan(patient, plans_folder)
            except FileNotFoundError:
                plan = None
        return render_template_string(PAGE, style=STYLE, sessions=sessions, patient=patient,
                                      groups=exercise_groups(sessions), patients=patient_names(),
                                      plan=plan, plan_rows=plan_rows(plan, sessions) if plan else [])

    @app.route("/plans", methods=["GET", "POST"])
    def plans():
        error, status = None, 200
        if request.method == "POST":
            try:
                plan = plan_from_form(request.form)
                save_plan(plan, plans_folder)
                return redirect(url_for("plans", saved=plan.patient))
            except ValueError as err:
                error, status = str(err), 400
                form = form_from_request(request.form)
        else:
            existing = None
            if request.args.get("patient"):
                try:
                    existing = load_plan(request.args["patient"], plans_folder)
                except FileNotFoundError:
                    existing = None
            form = blank_form(existing)
        page = render_template_string(PLANS_PAGE, style=STYLE, form=form, error=error,
                                      saved=request.args.get("saved"), sides=SIDES,
                                      exercises=list(EXERCISES.values()),
                                      plans=list_plans(plans_folder))
        return page, status

    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ReMotion physiotherapist dashboard")
    parser.add_argument("--host", default="127.0.0.1",
                        help="127.0.0.1 = this computer only; 0.0.0.0 = every device on the network")
    parser.add_argument("--port", type=int, default=5000)
    return parser.parse_args(argv)


def addresses(host, port):
    """The links to print for the user."""
    if host not in ("0.0.0.0", "::"):
        return [f"http://{host}:{port}"]
    name = socket.gethostname().split(".")[0]
    return [f"http://{name}.local:{port}", f"http://127.0.0.1:{port}"]


def main(argv=None, app=None):
    args = parse_args(argv)
    app = app or create_app()
    print("Dashboard: " + "  or  ".join(addresses(args.host, args.port)))
    if args.host in ("0.0.0.0", "::"):
        print("Open to every device on this network (no login). Ctrl+C to stop.")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
