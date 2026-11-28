import streamlit as st
import requests
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(page_title="Vijayawada Heatwave Forecast", page_icon="🔥", layout="wide")

# -----------------------
# HEADER
# -----------------------
st.markdown("""
<div style="background: linear-gradient(90deg, #f093fb, #f5576c); padding: 20px; border-radius: 12px; text-align: center; color: white;">
    <h1>🔥 Vijayawada Heatwave Forecast 🌞</h1>
    <p style="font-size:18px;">Live weather forecast with IMD classification</p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# UTILITY FUNCTIONS
# -----------------------
def bucket_severity_imd(temp_max, temp_min=None):
    if temp_max >= 45 or (temp_min and temp_min >= 30):
        return "Severe Heatwave"
    if temp_max >= 42:
        return "High Heatwave"
    if temp_max >= 40:
        return "Moderate Heatwave"
    if temp_max >= 37:
        return "Low Heatwave"
    return "No Heatwave"

severity_colors = {
    "Severe Heatwave": "#ff0000",
    "High Heatwave": "#ff5733",
    "Moderate Heatwave": "#ffa500",
    "Low Heatwave": "#ffd633",
    "No Heatwave": "#90ee90",
}

def rainfall_classification_imd(rain_mm):
    """
    IMD Rainfall Classification:
    Trace: < 2.5 mm (No Rain)
    Light: 2.5 - 15.5 mm
    Moderate: 15.6 - 64.4 mm
    Heavy: 64.5 - 115.5 mm
    Very Heavy: 115.6 - 204.4 mm
    Extremely Heavy: > 204.5 mm
    """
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
    "Very Heavy Rain": "#000080",
    "Extremely Heavy Rain": "#8b0000",
}

def generate_suggestions(temp_max, rain_mm, severity):
    suggestions = []
    if severity in ["High Heatwave", "Severe Heatwave"]:
        suggestions.append(("⚠️ High heat alert: Stay hydrated & avoid peak sun (11:00–15:00)",
                            "⚠️ తీవ్రమైన వేడి హెచ్చరిక: నీరు ఎక్కువగా తాగండి మరియు మధ్యాహ్నం 11:00–15:00 మధ్య బయటకు వెళ్ళవద్దు"))
        suggestions.append(("Cooling centers & vulnerable population checks recommended.",
                            "చల్లని కేంద్రాలను ఉపయోగించండి & వృద్ధులు/పిల్లలను పరిశీలించండి"))
    elif severity == "Moderate Heatwave":
        suggestions.append(("⚠️ Moderate heat: Reduce outdoor exposure during peak hours.",
                            "⚠️ మోస్తరు వేడి: మధ్యాహ్నం సమయంలో బయట ఉండడాన్ని తగ్గించండి"))
    else:
        suggestions.append(("No significant heat risk; normal precautions.",
                            "గణనీయమైన వేడి ప్రమాదం లేదు; సాధారణ జాగ్రత్తలు సరిపోతాయి"))

    rain_level = rainfall_classification_imd(rain_mm)
    if rain_level == "Extremely Heavy Rain":
        suggestions.append(("⛈️ Extremely heavy rainfall: Emergency alert! Stay indoors, avoid all travel.",
                            "⛈️ అత్యంత భారీ వర్షం: అత్యవసర హెచ్చరిక! ఇంట్లోనే ఉండండి, ప్రయాణం చేయవద్దు"))
    elif rain_level == "Very Heavy Rain":
        suggestions.append(("🌧️ Very heavy rainfall: Stay indoors, avoid travel & flood-prone areas.",
                            "🌧️ చాలా భారీ వర్షం: ఇంట్లోనే ఉండండి, ప్రయాణం చేయవద్దు & నీరు చేరే ప్రాంతాలకు వెళ్లవద్దు"))
    elif rain_level == "Heavy Rain":
        suggestions.append(("🌧️ Heavy rainfall expected: Prepare drainage & avoid flood-prone areas.",
                            "🌧️ భారీ వర్షం: నీటి పారుదల సక్రమంగా ఉండేలా చూసుకోండి, నీరు చేరే ప్రాంతాలకు వెళ్లవద్దు"))
    elif rain_level == "Moderate Rain":
        suggestions.append(("🌦️ Moderate rain: Carry umbrella & plan accordingly.",
                            "🌦️ మోస్తరు వర్షం: గొడుగు తీసుకెళ్ళండి మరియు తగిన విధంగా ప్రణాళిక చేసుకోండి"))
    elif rain_level == "Light Rain":
        suggestions.append(("☔ Light rain: Minor precautions needed.",
                            "☔ తేలికపాటి వర్షం: చిన్న జాగ్రత్తలు తీసుకోండి"))
    else:
        suggestions.append(("☀️ No rain expected today.",
                            "☀️ ఈ రోజు వర్షం ఉండదు"))

    return suggestions

# -----------------------
# FETCH LIVE WEATHER DATA
# -----------------------
@st.cache_data(ttl=3600)  # Cache for 1 hour
def fetch_weather_data():
    # Vijayawada coordinates
    lat, lon = 16.5062, 80.6480
    
    # Open-Meteo API endpoint
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia/Kolkata&forecast_days=7"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        return {
            'dates': data['daily']['time'],
            'temps_max': data['daily']['temperature_2m_max'],
            'temps_min': data['daily']['temperature_2m_min'],
            'precipitation': data['daily']['precipitation_sum']
        }
    except Exception as e:
        st.error(f"Error fetching weather data: {e}")
        return None

# Fetch weather data
weather_data = fetch_weather_data()

if weather_data is None:
    st.error("Unable to fetch weather data. Please try again later.")
    st.stop()

# Show raw API data for debugging (expandable section)
# with st.expander("🔍 View Raw API Data (For Verification)"):
#     st.json({
#         'dates': weather_data['dates'],
#         'max_temps_celsius': weather_data['temps_max'],
#         'min_temps_celsius': weather_data['temps_min'],
#         'precipitation_mm': weather_data['precipitation']
#     })
#     st.info("💡 Rainfall Classification: No Rain (<2.5mm), Light (2.5-15.5mm), Moderate (15.6-64.4mm), Heavy (64.5-115.5mm), Very Heavy (115.6-204.4mm), Extremely Heavy (>204.5mm)")

# -----------------------
# PROCESS DATA
# -----------------------
# Format dates for display
dates = [datetime.strptime(d, '%Y-%m-%d').strftime('%d %b %Y') for d in weather_data['dates']]
temps_max = weather_data['temps_max']
temps_min = weather_data['temps_min']
rains = weather_data['precipitation']

severities = [bucket_severity_imd(tmax, tmin) for tmax, tmin in zip(temps_max, temps_min)]
suggestions_list = [generate_suggestions(tmax, rain, sev) for tmax, rain, sev in zip(temps_max, rains, severities)]

# -----------------------
# SIDEBAR
# -----------------------
st.sidebar.header("📅 Select Forecast Day")
selected_date = st.sidebar.radio("Choose a day:", dates, index=0)
day_index = dates.index(selected_date)

# -----------------------
# DISPLAY SELECTED DAY
# -----------------------
st.subheader(f"Forecast for Vijayawada on {selected_date}")
col1, col2 = st.columns([1,2])
with col1:
    st.markdown(f"🌡️ Max Temp: **{temps_max[day_index]:.1f}°C** | Min Temp: **{temps_min[day_index]:.1f}°C**")
    st.markdown(f"☔ Rainfall: **{rains[day_index]:.1f} mm**")
    st.markdown(
        f"<div style='padding:15px; font-size:22px; border-radius:12px; background:{severity_colors[severities[day_index]]}; text-align:center; color:white; font-weight:bold;'>{severities[day_index]}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='padding:15px; font-size:22px; border-radius:12px; background:{rain_colors[rainfall_classification_imd(rains[day_index])]}; text-align:center; color:white; font-weight:bold;'>{rainfall_classification_imd(rains[day_index])}</div>",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown("### Suggestions & Safety Guidance (English + Telugu)")
    for en, te in suggestions_list[day_index]:
        st.markdown(f"- {en}<br><span style='color:blue'>👉 {te}</span>", unsafe_allow_html=True)

# -----------------------
# HEATWAVE OCCURRENCE SUMMARY
# -----------------------
st.subheader("🔥 Heatwave Occurrence Summary (Next 7 Days)")
heatwave_days = [(d, sev, tmax) for d, sev, tmax in zip(dates, severities, temps_max) if sev != "No Heatwave"]

if heatwave_days:
    st.markdown("### Heatwave detected on the following days:")
    for d, sev, tmax in heatwave_days:
        st.markdown(
            f"<div style='padding:10px; margin:5px 0; border-radius:8px; background:{severity_colors[sev]}; color:white; font-weight:bold;'>"
            f"{d}: {sev} (Max Temp {tmax:.1f}°C)"
            f"</div>",
            unsafe_allow_html=True,
        )
else:
    st.success("✅ No heatwave expected in the next 7 days.")

# -----------------------
# RAINFALL SUMMARY
# -----------------------
st.subheader("🌧️ Rainfall Summary (Next 7 Days)")
rainy_days = [(d, rainfall_classification_imd(r), r) for d, r in zip(dates, rains) if r >= 2.5]

if rainy_days:
    st.markdown("### Rain expected on the following days:")
    for d, rain_class, rain_amt in rainy_days:
        st.markdown(
            f"<div style='padding:10px; margin:5px 0; border-radius:8px; background:{rain_colors[rain_class]}; color:white; font-weight:bold;'>"
            f"{d}: {rain_class} ({rain_amt:.1f} mm)"
            f"</div>",
            unsafe_allow_html=True,
        )
else:
    st.info("ℹ️ No significant rainfall expected in the next 7 days.")

# -----------------------
# 7-DAY VISUALIZATION
# -----------------------
st.subheader("7-Day Temperature & Rainfall Overview")
fig, ax1 = plt.subplots(figsize=(12,5))
ax1.plot(dates, temps_max, marker="o", color="tab:red", label="Max Temp (°C)", linewidth=2)
ax1.plot(dates, temps_min, marker="o", color="tab:orange", label="Min Temp (°C)", linewidth=2)
ax1.set_xlabel("Date", fontsize=12)
ax1.set_ylabel("Temperature (°C)", color="tab:red", fontsize=12)
ax1.tick_params(axis='y', labelcolor="tab:red")
ax1.tick_params(axis='x', rotation=45)
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.bar(dates, rains, alpha=0.5, color="tab:blue", label="Rainfall (mm)")
ax2.set_ylabel("Rainfall (mm)", color="tab:blue", fontsize=12)
ax2.tick_params(axis='y', labelcolor="tab:blue")
ax2.legend(loc="upper right")

# Highlight selected day
ax1.axvspan(day_index-0.4, day_index+0.4, color='yellow', alpha=0.2)

fig.tight_layout()
st.pyplot(fig)

# -----------------------
# FOOTER
# -----------------------
st.markdown(f"""
<hr>
<div style="text-align:center; color:gray;">
    <p>© 2025 Vijayawada Heatwave Forecast Dashboard. All rights reserved.</p>
    <p style="font-size:12px;">Last updated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}</p>
    <p style="font-size:12px;">Data source: Open-Meteo API | Developed for research and public awareness purposes.</p>
</div>
""", unsafe_allow_html=True)