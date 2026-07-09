import streamlit as st
import pandas as pd
import joblib

# --------------------------
# PAGE CONFIG
# --------------------------

st.set_page_config(
    page_title="Prediction",
    page_icon="⚽",
    layout="wide"
)

# --------------------------
# LOAD DATA
# --------------------------

df = pd.read_csv("/content/fifa_prematch_dataset.csv")

model = joblib.load("models/fifa_prediction_model.pkl")
encoders = joblib.load("models/label_encoders.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# --------------------------
# TITLE
# --------------------------

st.title("⚽ FIFA World Cup Prediction")

st.write("Choose a team to predict its tournament performance.")

st.divider()

# --------------------------
# TEAM SELECTION
# --------------------------

team = st.selectbox(
    "Select Team",
    sorted(df["team"].unique())
)

team_data = df[df["team"] == team].iloc[0].copy()

# --------------------------
# TEAM INFO
# --------------------------

st.subheader("📊 Team Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "FIFA Rank",
        int(team_data["rank"])
    )

    st.metric(
        "Average Age",
        round(team_data["squad_avg_age"],1)
    )

    st.metric(
        "Squad Size",
        int(team_data["squad_size"])
    )

with col2:

    st.metric(
        "ELO Rating",
        int(team_data["elo_rating_2022final"])
    )

    st.metric(
        "Average Caps",
        round(team_data["squad_avg_caps"],1)
    )

    st.metric(
        "Experience Ratio",
        round(team_data["squad_experience_ratio"],2)
    )

with col3:

    st.metric(
        "Top 5 League Ratio",
        round(team_data["top5_league_ratio"],2)
    )

    st.metric(
        "Host",
        "Yes" if team_data["is_host"]==1 else "No"
    )

    st.metric(
        "Confederation",
        team_data["confederation"]
    )

st.divider()

# --------------------------
# PREDICTION
# --------------------------

if st.button("🔮 Predict Performance", use_container_width=True):

    sample = team_data.copy()

    sample = sample.drop("team")

    sample["confederation"] = encoders["confederation"].transform(
        [sample["confederation"]]
    )[0]

    sample["best_wc_finish"] = encoders["best_wc_finish"].transform(
        [sample["best_wc_finish"]]
    )[0]

    sample = sample[feature_columns]

    sample = pd.DataFrame([sample])

    prediction = model.predict(sample)[0]

    probs = model.predict_proba(sample)[0]

    prediction = encoders["stage_reached"].inverse_transform(
        [prediction]
    )[0]

    confidence = probs.max()*100

    st.success(f"🏆 Predicted Stage : **{prediction}**")

    st.progress(float(confidence)/100)

    st.write(f"Confidence : **{confidence:.2f}%**")

    st.subheader("Stage Probabilities")

    labels = encoders["stage_reached"].classes_

    for label, prob in zip(labels, probs):

        st.write(label)

        st.progress(float(prob))
