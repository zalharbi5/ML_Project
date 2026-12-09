"""Local CS435 demonstration. Group members: Fahad Mohammed Al-Rashed (442106640), Zyad Musa Al-Harbi (441109233), Yunus Ali Alrebdi (441109140)."""

import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "models" / "logistic_regression.joblib"
SENSOR_GROUPS = {
    "Temperature": ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp"],
    "Light": ["S1_Light", "S2_Light", "S3_Light", "S4_Light"],
    "Sound": ["S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound"],
    "CO₂": ["S5_CO2", "S5_CO2_Slope"],
    "PIR motion": ["S6_PIR", "S7_PIR"],
}
FEATURES = [feature for columns in SENSOR_GROUPS.values() for feature in columns]
UNITS = {"Temperature": "°C", "Light": "lux", "Sound": "V"}

# Validation observations in their original sensor units, one per occupancy class.
EXAMPLES = [
    {
        "timestamp": "2017-12-25 12:41:33",
        "actual": 0,
        "readings": {
            "S1_Temp": 25.25,
            "S2_Temp": 25.25,
            "S3_Temp": 25.13,
            "S4_Temp": 25.88,
            "S1_Light": 16.0,
            "S2_Light": 19.0,
            "S3_Light": 70.0,
            "S4_Light": 50.0,
            "S1_Sound": 0.08,
            "S2_Sound": 0.06,
            "S3_Sound": 0.06,
            "S4_Sound": 0.1,
            "S5_CO2": 355.0,
            "S5_CO2_Slope": 0.0,
            "S6_PIR": 0.0,
            "S7_PIR": 0.0
        }
    },
    {
        "timestamp": "2017-12-23 15:32:54",
        "actual": 1,
        "readings": {
            "S1_Temp": 25.88,
            "S2_Temp": 26.81,
            "S3_Temp": 25.5,
            "S4_Temp": 26.25,
            "S1_Light": 120.0,
            "S2_Light": 25.0,
            "S3_Light": 48.0,
            "S4_Light": 35.0,
            "S1_Sound": 0.31,
            "S2_Sound": 0.09,
            "S3_Sound": 0.07,
            "S4_Sound": 0.07,
            "S5_CO2": 415.0,
            "S5_CO2_Slope": -1.76153846154,
            "S6_PIR": 0.0,
            "S7_PIR": 0.0
        }
    },
    {
        "timestamp": "2017-12-23 17:02:15",
        "actual": 2,
        "readings": {
            "S1_Temp": 26.13,
            "S2_Temp": 25.81,
            "S3_Temp": 25.69,
            "S4_Temp": 26.38,
            "S1_Light": 119.0,
            "S2_Light": 24.0,
            "S3_Light": 192.0,
            "S4_Light": 14.0,
            "S1_Sound": 0.45,
            "S2_Sound": 0.11,
            "S3_Sound": 1.34,
            "S4_Sound": 0.25,
            "S5_CO2": 640.0,
            "S5_CO2_Slope": 2.31923076923,
            "S6_PIR": 1.0,
            "S7_PIR": 0.0
        }
    },
    {
        "timestamp": "2017-12-23 18:07:36",
        "actual": 3,
        "readings": {
            "S1_Temp": 26.25,
            "S2_Temp": 26.19,
            "S3_Temp": 25.88,
            "S4_Temp": 26.38,
            "S1_Light": 150.0,
            "S2_Light": 234.0,
            "S3_Light": 186.0,
            "S4_Light": 10.0,
            "S1_Sound": 0.08,
            "S2_Sound": 0.34,
            "S3_Sound": 0.12,
            "S4_Sound": 0.07,
            "S5_CO2": 915.0,
            "S5_CO2_Slope": 4.08846153846,
            "S6_PIR": 0.0,
            "S7_PIR": 0.0
        }
    }
]


@st.cache_resource
def load_model():
    """Load the approved classifier and its fitted scaler together."""
    return joblib.load(MODEL_PATH)


def predict_occupancy(readings, model):
    """Validate individual readings and preserve the training feature order."""
    for group, columns in SENSOR_GROUPS.items():
        for column in columns:
            value = readings[column]
            if value is None or not isfinite(value):
                raise ValueError(f"Enter a finite number for {column}.")
            if group == "PIR motion" and value not in (0, 1):
                raise ValueError(f"Use 0 or 1 for {column}.")
            if (group in ("Light", "Sound") or column == "S5_CO2") and value < 0:
                raise ValueError(f"Enter zero or a positive number for {column}.")

    row = pd.DataFrame([readings], columns=FEATURES)
    return int(model.predict(row)[0])


def sensor_input(group, column, defaults, source):
    key = f"{source}:{column}"
    value = defaults.get(column)
    if group == "PIR motion":
        return st.selectbox(column, (0, 1), index=None if value is None else int(value),
                            format_func=lambda flag: f"{flag} · {'motion' if flag else 'no motion'}",
                            key=key)
    if column == "S5_CO2_Slope":
        return st.number_input(f"{column} (ppm per sample step)", value=value, key=key,
                               step=0.01, format="%.12g",
                               help="Slope from a trailing fit over 25 CO₂ readings, as in the UCI data.")
    units = "ppm" if column == "S5_CO2" else UNITS[group]
    return st.number_input(f"{column} ({units})", value=value, key=key, step=0.01, format="%.8g")


def main():
    st.set_page_config(page_title="Smart Room Occupancy", layout="centered")
    st.title("Smart Room Occupancy")
    st.caption("Educational prototype for 0, 1, 2, or 3 occupants in one experimental room. "
               "January had no one-person examples. The selected model recognized only 6 of "
               "177 three-person readings in that retrospective evaluation.")

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Extract the complete Project_Code.zip to restore models/logistic_regression.joblib.")
        st.stop()

    st.markdown("**Model:** Logistic Regression · All groups")
    source = st.selectbox(
        "Sensor readings", [None, *range(len(EXAMPLES))],
        format_func=lambda i: "Enter readings manually" if i is None
        else f"Recorded example {i + 1} · {EXAMPLES[i]['timestamp']}",
    )
    defaults = {} if source is None else EXAMPLES[source]["readings"]

    with st.form("readings"):
        readings = {}
        for group, columns in SENSOR_GROUPS.items():
            st.markdown(f"**{group}**")
            input_columns = st.columns(2)
            for index, column in enumerate(columns):
                with input_columns[index % 2]:
                    readings[column] = sensor_input(group, column, defaults, source)
        submit = st.form_submit_button("Estimate occupancy", type="primary")

    if submit:
        try:
            count = predict_occupancy(readings, model)
        except ValueError as error:
            st.error(str(error))
            return
        st.metric("Estimated occupants", count)
        if source is not None and readings == defaults:
            st.caption(f"Recorded occupancy for this example: {EXAMPLES[source]['actual']}")


if __name__ == "__main__":
    main()
