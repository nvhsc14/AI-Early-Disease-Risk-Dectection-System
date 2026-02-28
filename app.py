import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import pyttsx3

# ------------------ TEXT TO SPEECH ------------------
def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ------------------ LOAD MODEL ------------------
model = joblib.load("risk_model.pkl")

st.title("AI Weekly Early Disease Risk Detection")
st.header("🩺 Health Data Collection")

# ------------------ SESSION STATE INIT ------------------
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "avg_values" not in st.session_state:
    st.session_state.avg_values = None

# ------------------ INPUT SECTION ------------------
with st.expander("Enter Weekly Health Data", expanded=True):

    weekly_data = []

    for day in range(1, 8):
        st.markdown(f"### Day {day}")
        col1, col2 = st.columns(2)

        with col1:
            hrv = st.number_input(f"HRV (20-100)", 20, 100, key=f"hrv{day}")
            sleep = st.number_input(f"Sleep Hours (0-12)", 0.0, 12.0, key=f"sleep{day}")

        with col2:
            activity = st.number_input(f"Daily Steps (0-20000)", 0, 20000, key=f"act{day}")
            voice = st.slider(f"Voice Stress (0-1)", 0.0, 1.0, key=f"voice{day}")

        weekly_data.append([hrv, sleep, activity, voice])

# ------------------ PREDICT BUTTON ------------------
if st.button("Analyze Weekly Health"):

    weekly_array = np.array(weekly_data)
    avg_values = np.mean(weekly_array, axis=0)

    avg_hrv, avg_sleep, avg_activity, avg_voice = avg_values
    input_data = np.array([[avg_hrv, avg_sleep, avg_activity, avg_voice]])

    prediction = model.predict(input_data)[0]

    st.session_state.prediction = prediction
    st.session_state.avg_values = avg_values

# ------------------ SHOW RESULTS ------------------
if st.session_state.prediction is not None:

    prediction = st.session_state.prediction
    avg_hrv, avg_sleep, avg_activity, avg_voice = st.session_state.avg_values

    st.write("### Prediction Result:", prediction)

    if prediction == 0:
        message = "Good health condition. Keep it up."
        st.success("🟢 Good Health Condition! Keep it up!")

    elif prediction == 1:
        message = "Moderate risk detected. Improve sleep and activity."
        st.warning("🟡 Moderate Risk! Improve sleep and routine.")

    else:
        message = "High risk detected. Visit a doctor immediately."
        st.error("🔴 High Risk! Visit doctor immediately.")

    speak(message)

    # ------------------ METRICS ------------------
    st.markdown("## Weekly Average Signals")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Avg HRV", round(avg_hrv,1))
    col2.metric("Avg Sleep", round(avg_sleep,1))
    col3.metric("Avg Steps", round(avg_activity,1))
    col4.metric("Avg Voice Stress", round(avg_voice,2))

    # ------------------ RADAR CHART ------------------
    st.markdown("## 🕸 Health Signal Radar Analysis")

    categories = ["HRV", "Sleep", "Activity", "Voice"]
    values = [
        avg_hrv/100,
        avg_sleep/10,
        avg_activity/15000,
        avg_voice
    ]

    values += values[:1]

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)

    st.pyplot(fig)

# ------------------ WEARABLE UPLOAD ------------------
st.header("⌚ Upload Wearable Data (Optional)")
uploaded_file = st.file_uploader("Upload Smartwatch CSV file")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.success("Wearable data uploaded successfully!")
    st.dataframe(data)

# ------------------ ACCESSIBILITY MODE ------------------
access_mode = st.checkbox("Enable High Contrast Accessibility Mode")

if access_mode:
    st.markdown("""
        <style>
        body { background-color: black; color: white; }
        .stButton>button { font-size: 20px; }
        </style>
    """, unsafe_allow_html=True)

st.info("🔔 System Ready")