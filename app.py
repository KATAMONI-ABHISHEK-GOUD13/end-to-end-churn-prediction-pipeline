"""Optional single-file web UI for the churn model.

Run:  pip install flask  &&  python app.py
Then open http://127.0.0.1:5000

This is a thin wrapper over the same saved pipeline the CLI uses, so the model
and preprocessing are identical.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from flask import Flask, request

app = Flask(__name__)
MODEL = joblib.load("models/churn_model.joblib")
with open("models/schema.json") as f:
    SCHEMA = json.load(f)


def defaults():
    rec = {c: m["default"] for c, m in SCHEMA["numeric"].items()}
    rec.update({c: m["default"] for c, m in SCHEMA["categorical"].items()})
    return rec


def field_html(col: str, current: dict) -> str:
    if col in SCHEMA["numeric"]:
        val = current.get(col, SCHEMA["numeric"][col]["default"])
        return (f'<label>{col}<input name="{col}" type="number" step="any" '
                f'value="{val}"></label>')
    meta = SCHEMA["categorical"][col]
    val = current.get(col, meta["default"])
    opts = "".join(
        f'<option {"selected" if c == val else ""}>{c}</option>'
        for c in meta["choices"]
    )
    return f'<label>{col}<select name="{col}">{opts}</select></label>'


PAGE = """<!doctype html><html><head><title>Churn predictor</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem}}
form{{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}}
label{{display:flex;flex-direction:column;font-size:.8rem;color:#444}}
input,select{{padding:.4rem;margin-top:.2rem}}
button{{grid-column:1/3;padding:.7rem;font-size:1rem;background:#4C72B0;color:#fff;border:0;border-radius:6px;cursor:pointer}}
.result{{grid-column:1/3;padding:1rem;border-radius:8px;text-align:center;font-size:1.1rem}}
</style></head><body>
<h1>Customer churn predictor</h1>
<form method="post">{fields}<button>Predict</button>{result}</form>
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def index():
    current = defaults()
    result = ""
    if request.method == "POST":
        for col in SCHEMA["order"]:
            raw = request.form.get(col, "")
            if col in SCHEMA["numeric"]:
                current[col] = float(raw)
            else:
                current[col] = raw
        row = pd.DataFrame([current])[SCHEMA["order"]]
        prob = float(MODEL.predict_proba(row)[:, 1][0])
        color = "#d9534f" if prob >= 0.5 else "#5cb85c"
        verdict = "WILL CHURN" if prob >= 0.5 else "will stay"
        result = (f'<div class="result" style="background:{color};color:#fff">'
                  f'{prob:.1%} churn probability &mdash; {verdict}</div>')

    fields = "".join(field_html(c, current) for c in SCHEMA["order"])
    return PAGE.format(fields=fields, result=result)


if __name__ == "__main__":
    app.run(debug=True)
