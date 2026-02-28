import streamlit as st
import pandas as pd
import pickle

# ==================================
# LOAD MODEL PACKAGE
# ==================================

@st.cache_resource
def load_package():
    with open("ipl_model_clean.pkl", "rb") as f:
        return pickle.load(f)

package = load_package()

model = package["model"]
model_columns = package["columns"]
teams = package["teams"]
venues = package["venues"]
team_stats = package["team_stats"]
venue_avg = package["venue_avg"]

st.title("🏏 IPL Match Predictor")

st.subheader("Enter Match Details")

# ==================================
# ONLY 6 USER INPUTS
# ==================================

team1 = st.selectbox("Team 1(Team batting first)", teams)
team2 = st.selectbox("Team 2(Team bowling first)", teams)

venue = st.selectbox("Venue", venues)

toss_winner = st.selectbox("Toss Winner", [team1, team2])
toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

first_innings_score = st.number_input(
    "First Innings Score",
    min_value=50,
    max_value=300,
    value=150
)

# ==================================
# PREDICTION
# ==================================

if st.button("Predict Winner"):

    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0

    # =============================
    # AUTO-CALCULATED FEATURES
    # =============================

    input_df["first_innings_score"] = first_innings_score

    # Venue relative scoring
    avg_score = venue_avg.get(venue, 150)
    input_df["score_vs_venue_avg"] = first_innings_score - avg_score

    # Team stats
    input_df["team1_win_pct"] = team_stats[team1]["win_pct"]
    input_df["team2_win_pct"] = team_stats[team2]["win_pct"]

    input_df["team1_elo"] = team_stats[team1]["elo"]
    input_df["team2_elo"] = team_stats[team2]["elo"]

    # =============================
    # ONE HOT ENCODING
    # =============================

    for col in model_columns:
        if col == f"team1_{team1}":
            input_df[col] = 1
        elif col == f"team2_{team2}":
            input_df[col] = 1
        elif col == f"venue_{venue}":
            input_df[col] = 1
        elif col == f"toss_winner_{toss_winner}":
            input_df[col] = 1
        elif col == f"toss_decision_{toss_decision}":
            input_df[col] = 1

    input_df = input_df[model_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"🏆 {team1} is likely to win!")
    else:
        st.success(f"🏆 {team2} is likely to win!")

    st.write(f"{team1} win probability: {probability[1]:.2f}")
    st.write(f"{team2} win probability: {probability[0]:.2f}")

    prob_df = pd.DataFrame({
        "Team": [team1, team2],
        "Probability": [probability[1], probability[0]]
    })

    st.bar_chart(prob_df.set_index("Team"))