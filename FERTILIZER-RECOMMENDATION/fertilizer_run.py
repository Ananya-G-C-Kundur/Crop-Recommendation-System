import sys
import json
import pickle
import numpy as np

# Load model + encoders
model = pickle.load(open("fertilizer_model.pkl", "rb"))
soil_label = pickle.load(open("soil_label.pkl", "rb"))
crop_label = pickle.load(open("crop_label.pkl", "rb"))
fert_label = pickle.load(open("fert_label.pkl", "rb"))

# Read CLI arguments
temperature = float(sys.argv[1])
humidity = float(sys.argv[2])
moisture = float(sys.argv[3])
soil_type = sys.argv[4]
crop_type = sys.argv[5]
N = float(sys.argv[6])
K = float(sys.argv[7])
P = float(sys.argv[8])

# Case-insensitive matching
soil_classes_lower = [s.lower() for s in soil_label.classes_]
crop_classes_lower = [c.lower() for c in crop_label.classes_]

if soil_type.lower() not in soil_classes_lower:
    print(json.dumps({"error": "Soil Type Not Found"}))
    sys.exit()

if crop_type.lower() not in crop_classes_lower:
    print(json.dumps({"error": "Crop Type Not Found"}))
    sys.exit()

correct_soil = soil_label.classes_[soil_classes_lower.index(soil_type.lower())]
correct_crop = crop_label.classes_[crop_classes_lower.index(crop_type.lower())]

soil_encoded = soil_label.transform([correct_soil])[0]
crop_encoded = crop_label.transform([correct_crop])[0]

# Make prediction
features = np.array([[temperature, humidity, moisture,
                      soil_encoded, crop_encoded,
                      N, K, P]])

pred = model.predict(features)[0]
fertilizer_name = fert_label.inverse_transform([pred])[0]

# Return JSON
print(json.dumps({"fertilizer": fertilizer_name}))
