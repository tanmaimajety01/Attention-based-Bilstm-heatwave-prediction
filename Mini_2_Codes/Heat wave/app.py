import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from datetime import datetime
import matplotlib.pyplot as plt

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(page_title="Vijayawada Weather Forecast", page_icon="🌞", layout="wide")

# -----------------------
# LOAD MODELS & DATA
# -----------------------
@st.cache_resource
def load_files():
    data = pd.read_csv("Vijaywada_Data_2025.csv")
    with open("pickle.pkl", "rb") as f:
        rf_model = pickle.load(f)
    heatwave_model = load_model("heatwave_bilstm_attention.h5")
    rainfall_model = load_model("Rainfall_bilstm_attention.h5")
    return data, rf_model, heatwave_model, rainfall_model

data, rf_model, heatwave_model, rainfall_model = load_files()

# -----------------------
# HEADER
# -----------------------
st.markdown("""
<div style="background: linear-gradient(90deg, #f093fb, #f5576c); padding: 20px; border-radius: 12px; text-align: center; color: white;">
    <h1>🌞 Vijayawada 7-Day Heatwave & Rainfall Forecast 🌧️</h1>
    <p style="font-size:18px;">Predicted from local dataset using ML models (No API)</p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# UTILITY FUNCTIONS
# -----------------------
def bucket_severity_imd(temp_max, temp_min=None):
    if temp_max >= 45 or (temp_min and temp_min >= 30):
        return "Severe"
    if temp_max >= 42:
        return "High"
    if temp_max >= 40:
        return "Moderate"
    if temp_max >= 37:
        return "Low"
    return "No Heatwave"

severity_colors = {
    "Severe": "#ff0000",
    "High": "#ff5733",
    "Moderate": "#ffa500",
    "Low": "#ffd633",
    "No Heatwave": "#90ee90",
}

def rainfall_classification_imd(rain_mm):
    if rain_mm is None or rain_mm < 5.5:
        return "No Rain"
    elif rain_mm < 11:
        return "Light Rain"
    elif rain_mm < 64.5:
        return "Moderate Rain"
    elif rain_mm < 115.6:
        return "Heavy Rain"
    elif rain_mm < 204.5:
        return "Very Heavy Rain"
    else:
        return "Extremely Heavy Rain"

rain_colors = {
    "No Rain": "#90ee90",
    "Light Rain": "#87cefa",
    "Moderate Rain": "#4682b4",
    "Heavy Rain": "#00008b",
}

def generate_suggestions(temp_max, rain_mm, severity):
    suggestions = []
    if severity in ["High", "Severe"]:
        suggestions.append(("⚠️ High heat alert: Stay hydrated & avoid peak sun (11:00–15:00)",
                            "⚠️ తీవ్రమైన వేడి హెచ్చరిక: నీరు ఎక్కువగా తాగండి మరియు మధ్యాహ్నం 11:00–15:00 మధ్య బయటకు వెళ్ళవద్దు"))
        suggestions.append(("Cooling centers & vulnerable population checks recommended.",
                            "చల్లని కేంద్రాలను ఉపయోగించండి & వృద్ధులు/పిల్లలను పరిశీలించండి"))
    elif severity == "Moderate":
        suggestions.append(("⚠️ Moderate heat: Reduce outdoor exposure during peak hours.",
                            "⚠️ మోస్తరు వేడి: మధ్యాహ్నం సమయంలో బయట ఉండడాన్ని తగ్గించండి"))
    else:
        suggestions.append(("No significant heat risk; normal precautions.",
                            "గణనీయమైన వేడి ప్రమాదం లేదు; సాధారణ జాగ్రత్తలు సరిపోతాయి"))

    rain_level = rainfall_classification_imd(rain_mm)
    if rain_level == "Heavy Rain":
        suggestions.append(("🌧️ Heavy rainfall expected: Prepare drainage & avoid flood-prone areas.",
                            "🌧️ భారీ వర్షం: నీటి పారుదల సక్రమంగా ఉండేలా చూసుకోండి, నీరు చేరే ప్రాంతాలకు వెళ్లవద్దు"))
    elif rain_level == "Moderate Rain":
        suggestions.append(("🌦️ Moderate rain: Carry umbrella & plan accordingly.",
                            "🌦️ మోస్తరు వర్షం: గొడుగు తీసుకెళ్ళండి మరియు తగిన విధంగా ప్రణాళిక చేసుకోండి"))
    elif rain_level == "Light Rain":
        suggestions.append(("☔ Light rain: Minor precautions needed.",
                            "☔ తేలికపాటి వర్షం: చిన్న జాగ్రత్తలు తీసుకోండి"))
    else:
        suggestions.append(("No rain expected today.",
                            "ఈ రోజు వర్షం ఉండదు"))
    return suggestions

def compute_influencing_factors(df):
    factors = {}
    factors["Max Temperature"] = df["T2M_MAX"].max() - df["T2M_MAX"].min()
    factors["Min Temperature"] = df["T2M_MIN"].max() - df["T2M_MIN"].min()
    factors["Rainfall"] = df["TS"].max()
    factors["Relative Humidity"] = df["RH2M"].max() - df["RH2M"].min()
    return sorted(factors.items(), key=lambda x: x[1], reverse=True)

# -----------------------
# PREDICT USING MODELS
# -----------------------
def generate_predictions(df):
    latest_data = df.tail(7).copy()
    X = latest_data[["T2M_MAX", "T2M_MIN", "T2M", "RH2M", "PS"]].values

    # Random Forest Rainfall Prediction
    rainfall_preds = rf_model.predict(X)
    rainfall_vals = np.clip(rainfall_preds, 0, None)

    # Heatwave Prediction
    X_seq = np.expand_dims(X, axis=0)
    heatwave_preds = heatwave_model.predict(X_seq)[0]
    rainfall_bilstm_preds = rainfall_model.predict(X_seq)[0]

    latest_data["Predicted_Max_Temp"] = heatwave_preds[:7]
    latest_data["Predicted_Rain"] = rainfall_vals[:7]  # Can also use rainfall_bilstm_preds[:7] if desired

    return latest_data

pred_data = generate_predictions(data)

# -----------------------
# UI DISPLAY
# -----------------------
dates = [f"{i+1:02d} Jun 2025" for i in range(len(pred_data))]
pred_data["Date"] = dates
severities = [bucket_severity_imd(x) for x in pred_data["Predicted_Max_Temp"]]
pred_data["Severity"] = severities
suggestions_list = [generate_suggestions(t, r, s) for t, r, s in zip(pred_data["Predicted_Max_Temp"], pred_data["Predicted_Rain"], pred_data["Severity"])]

st.sidebar.header("📅 Select Forecast Day")
selected_date = st.sidebar.radio("Choose a day:", dates, index=0)
day_index = dates.index(selected_date)

st.subheader(f"Forecast for Vijayawada on {selected_date}")
col1, col2 = st.columns([1, 2])
with col1:
    st.markdown(f"🌡️ Max Temp: **{pred_data['Predicted_Max_Temp'][day_index]:.1f}°C**")
    st.markdown(f"☔ Rainfall: **{pred_data['Predicted_Rain'][day_index]:.1f} mm**")
    st.markdown(
        f"<div style='padding:15px; font-size:22px; border-radius:12px; background:{severity_colors[pred_data['Severity'][day_index]]}; text-align:center; color:white; font-weight:bold;'>{pred_data['Severity'][day_index]}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='padding:15px; font-size:22px; border-radius:12px; background:{rain_colors[rainfall_classification_imd(pred_data['Predicted_Rain'][day_index])]}; text-align:center; color:white; font-weight:bold;'>{rainfall_classification_imd(pred_data['Predicted_Rain'][day_index])}</div>",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown("### Suggestions & Safety Guidance (English + Telugu)")
    for en, te in suggestions_list[day_index]:
        st.markdown(f"- {en}<br><span style='color:blue'>👉 {te}</span>", unsafe_allow_html=True)

# Heatwave Summary
st.subheader("🔥 Heatwave Occurrence Summary (June Example)")
heatwave_days = pred_data[pred_data["Severity"].isin(["Moderate", "High", "Severe"])]
if not heatwave_days.empty:
    for _, row in heatwave_days.iterrows():
        st.markdown(
            f"<div style='padding:10px; border-radius:8px; background:{severity_colors[row['Severity']]}; color:white; font-weight:bold;'>"
            f"{row['Date']}: {row['Severity']} Heatwave (Max Temp {row['Predicted_Max_Temp']:.1f}°C)"
            f"</div>",
            unsafe_allow_html=True,
        )
else:
    st.success("✅ No heatwave expected in June.")

# Influencing Factors
st.subheader("Key Influencing Features (Based on Dataset)")
influencing_factors = compute_influencing_factors(data)
for f, score in influencing_factors:
    st.markdown(f"- **{f}**: {score:.2f}")

# Visualization
st.subheader("7-Day Temperature & Rainfall Overview (June Example)")
fig, ax1 = plt.subplots(figsize=(12,5))
ax1.plot(pred_data["Date"], pred_data["Predicted_Max_Temp"], marker="o", color="tab:red", label="Max Temp (°C)")
ax1.set_xlabel("Date")
ax1.set_ylabel("Temperature (°C)", color="tab:red")
ax1.tick_params(axis='y', labelcolor="tab:red")
ax1.legend(loc="upper left")

ax2 = ax1.twinx()
ax2.bar(pred_data["Date"], pred_data["Predicted_Rain"], alpha=0.5, color="tab:blue", label="Rainfall (mm)")
ax2.set_ylabel("Rainfall (mm)", color="tab:blue")
ax2.tick_params(axis='y', labelcolor="tab:blue")
ax2.legend(loc="upper right")

ax1.axvspan(day_index-0.4, day_index+0.4, color='yellow', alpha=0.2)
fig.tight_layout()
st.pyplot(fig)

# Footer
st.markdown("""
<hr>
<div style="text-align:center; color:gray;">
    <p>© 2025 Vijayawada Weather Forecast Dashboard. All rights reserved.</p>
    <p style="font-size:12px;">Developed using local ML models without any external API.</p>
</div>
""", unsafe_allow_html=True)
