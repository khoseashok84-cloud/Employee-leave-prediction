import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "knn.pkl"), "rb") as f:
    model = pickle.load(f)

# Assumed label encoding (alphabetical). Check it against your training notebook.
FIELDS = {
    "Education": {"Bachelors": 0, "Masters": 1, "PHD": 2},
    "JoiningYear": {str(y): y for y in range(2012, 2019)},
    "City": {"Bangalore": 0, "New Delhi": 1, "Pune": 2},
    "PaymentTier": {"1": 1, "2": 2, "3": 3},
    "Age": {str(a): a for a in range(22, 42)},
    "Gender": {"Female": 0, "Male": 1},
    "EverBenched": {"No": 0, "Yes": 1},
    "ExperienceInCurrentDomain": {str(y): y for y in range(0, 8)},
}

PAGE = """<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee Leave Prediction</title>
<style>
body{font-family:'Segoe UI',sans-serif;margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;flex-direction:column;
background:linear-gradient(-45deg,#ff6b6b,#7b2ff7,#1e90ff,#00c9a7);background-size:400% 400%;animation:bg 12s ease infinite}
.card{width:min(380px,86vw);margin:1rem;padding:1.5rem;border-radius:20px;background:#ffffffee;color:#222;box-shadow:0 20px 50px #0005;animation:up .8s ease}
h2{text-align:center;margin-top:0}
label{display:block;font-weight:600}
select,button{display:block;width:100%;box-sizing:border-box;border-radius:10px;font-size:1rem}
select{margin:.25rem 0 .9rem;padding:.55rem;border:2px solid #ddd}
select:focus{border-color:#7b2ff7;outline:none}
button{padding:.8rem;border:0;color:#fff;font-weight:700;cursor:pointer;background:linear-gradient(90deg,#7b2ff7,#ff6b6b);transition:transform .2s}
button:hover{transform:scale(1.04)}
.result{text-align:center;padding:1rem;border-radius:12px;color:#fff;animation:pop .6s ease .3s both}
.stay{background:#087f5b}.leave{background:#c92a2a}
@keyframes bg{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
@keyframes up{from{opacity:0;transform:translateY(40px)}}
@keyframes pop{from{opacity:0;transform:scale(.4)}70%{transform:scale(1.08)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style>
<div class="card">
<h2>Employee Leave Prediction (KNN)</h2>
<form method="post">
{% for name, options in fields.items() %}
<label>{{ name }}
<select name="{{ name }}">
{% for o in options %}<option {% if form.get(name) == o %}selected{% endif %}>{{ o }}</option>{% endfor %}
</select></label>
{% endfor %}
<button>Predict</button>
</form>
{% if result %}<h3 class="result {{ 'leave' if 'leave' in result else 'stay' }}">{{ result }}</h3>{% endif %}
</div>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            row = {n: opts[request.form[n]] for n, opts in FIELDS.items()}
        except KeyError:
            return "Invalid input", 400
        X = pd.DataFrame([row], columns=model.feature_names_in_)
        pred = int(model.predict(X)[0])
        result = "Likely to leave" if pred == 1 else "Likely to stay"
    return render_template_string(PAGE, fields=FIELDS, form=request.form, result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
