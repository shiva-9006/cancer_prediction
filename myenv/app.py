from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the trained model
model_path = 'model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)


@app.route("/")
def home():
    # first time: no prediction
    return render_template("index.html", prediction_text=None)


@app.route("/predict", methods=["POST"])
def predict():
    # 1) Read NAME separately (string)
    name = request.form.get("name", "User")

    # 2) Read and convert numeric fields
    # These must be in the SAME ORDER as used when you trained your model
    age = int(request.form.get("age", 0) or 0)

    gender_str = request.form.get("gender", "")
    # Map gender string to number (change mapping to match your training data!)
    if gender_str.lower() == "male":
        gender = 1
    elif gender_str.lower() == "female":
        gender = 0
    else:
        gender = 2  # or 0/1 depending on your dataset

    smoking = int(request.form.get("smoking", 0) or 0)
    finger_discoloration = int(request.form.get("fingerDiscoloration", 0) or 0)
    mental_stress = int(request.form.get("mentalStress", 0) or 0)
    exposure_to_pollution = int(request.form.get("exposureToPollution", 0) or 0)
    long_term_illness = int(request.form.get("longTermIllness", 0) or 0)
    energy_level = float(request.form.get("energyLevel", 0) or 0)
    immune_weakness = int(request.form.get("immuneWeakness", 0) or 0)
    breathing_issue = int(request.form.get("breathingIssue", 0) or 0)
    alcohol_consumption = int(request.form.get("alcoholConsumption", 0) or 0)
    throat_discomfort = int(request.form.get("throatDiscomfort", 0) or 0)
    oxygen_saturation = float(request.form.get("oxygenSaturation", 0) or 0)
    chest_tightness = int(request.form.get("chestTightness", 0) or 0)
    family_history = int(request.form.get("familyHistory", 0) or 0)
    smoking_family_history = int(request.form.get("smokingFamilyHistory", 0) or 0)
    l_stress_immune = int(request.form.get("lStressImmune", 0) or 0)
  

    # 3) Build the feature vector (NO name, NO algorithm)
    features = [
        age,
        gender,
        smoking,
        finger_discoloration,
        mental_stress,
        exposure_to_pollution,
        long_term_illness,
        energy_level,
        immune_weakness,
        breathing_issue,
        alcohol_consumption,
        throat_discomfort,
        oxygen_saturation,
        chest_tightness,
        family_history,
        smoking_family_history,
        l_stress_immune,
        
    ]

    final_features = np.array([features])  # shape: (1, n_features)

    # 4) Predict
    prediction = model.predict(final_features)

    if prediction == 0:
        output = f"{name}, you do not have lung cancer"
    else:
        output = f"{name}, you  have lung cancer"

    # 5) Send result back into template
    return render_template("index.html", prediction_text=output)


if __name__ == "__main__":
    app.run(debug=True)
