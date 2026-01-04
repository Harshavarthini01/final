from flask import Flask, render_template
app = Flask(__name__)

@app.route("/")
def home():
    # These variables come from your predict.py
    attack = "Normal"
    probability = 1.0
    severity = "LOW"
    response = "No action needed"

    return render_template("index.html", attack=attack, probability=probability,
                           severity=severity, response=response)

if __name__ == "__main__":
    app.run(debug=True)
