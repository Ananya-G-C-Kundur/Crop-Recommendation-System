from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load trained model and encoders
model = pickle.load(open("fertilizer_model.pkl", "rb"))
soil_label = pickle.load(open("soil_label.pkl", "rb"))
crop_label = pickle.load(open("crop_label.pkl", "rb"))
fert_label = pickle.load(open("fert_label.pkl", "rb"))

@app.route('/fertilizer', methods=['POST'])
def fertilizer_recommend():
    data = request.get_json()

    try:
        # Read values from POST data
        temp = float(data["temperature"])
        humidity = float(data["humidity"])
        moisture = float(data["moisture"])

        soil = data["soil_type"].strip()
        crop = data["crop_type"].strip()

        nitrogen = float(data["nitrogen"])
        potassium = float(data["potassium"])
        phosphorous = float(data["phosphorous"])

        # Case-insensitive matching for soil & crop
        soil_classes_lower = [s.lower() for s in soil_label.classes_]
        crop_classes_lower = [c.lower() for c in crop_label.classes_]

        if soil.lower() not in soil_classes_lower:
            return jsonify({"recommendation": "❌ Soil Type not found in training data"})

        if crop.lower() not in crop_classes_lower:
            return jsonify({"recommendation": "❌ Crop Type not found in training data"})

        correct_soil = soil_label.classes_[soil_classes_lower.index(soil.lower())]
        correct_crop = crop_label.classes_[crop_classes_lower.index(crop.lower())]

        soil_encoded = soil_label.transform([correct_soil])[0]
        crop_encoded = crop_label.transform([correct_crop])[0]

        # Prepare input to model
        features = np.array([[temp, humidity, moisture,
                              soil_encoded, crop_encoded,
                              nitrogen, potassium, phosphorous]])

        pred = model.predict(features)[0]
        fertilizer_name = fert_label.inverse_transform([pred])[0]

        return jsonify({"recommendation": fertilizer_name})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    print("🚀 Fertilizer API running at http://127.0.0.1:5000")
    app.run(debug=True)
