import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("Fertilizer_recommendation.csv")  # your CSV file name

# Fix column names (strip spaces)
df.columns = df.columns.str.strip()

# 🔥 IMPORTANT: Use EXACT column names from CSV
X = df[[
    "Temparature",
    "Humidity",
    "Moisture",
    "Soil Type",
    "Crop Type",
    "Nitrogen",
    "Potassium",
    "Phosphorous"
]]

y = df["Fertilizer Name"]

# Label encoders
soil_enc = LabelEncoder()
crop_enc = LabelEncoder()
fert_enc = LabelEncoder()

df["Soil Type"] = soil_enc.fit_transform(df["Soil Type"])
df["Crop Type"] = crop_enc.fit_transform(df["Crop Type"])
df["Fertilizer Name"] = fert_enc.fit_transform(df["Fertilizer Name"])

# Update X after encoding
X = df[[
    "Temparature", "Humidity", "Moisture",
    "Soil Type", "Crop Type",
    "Nitrogen", "Potassium", "Phosphorous"
]]

y = df["Fertilizer Name"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model + encoders
pickle.dump(model, open("fertilizer_model.pkl", "wb"))
pickle.dump(soil_enc, open("soil_label.pkl", "wb"))
pickle.dump(crop_enc, open("crop_label.pkl", "wb"))
pickle.dump(fert_enc, open("fert_label.pkl", "wb"))

print("🔥 Model trained & saved successfully!")

