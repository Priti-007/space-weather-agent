"""
app.py
------
Streamlit dashboard for the Space Weather & Asteroid AI Assistant.

Features:
- Live KPI summary cards (solar flares & near-Earth asteroids)
- Interactive Plotly charts for NASA DONKI (FLR) and NASA NeoWs data
- LangGraph + Gemini chat box with expandable "Tools used" transparency
"""

from __future__ import annotations

import os
import uuid
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from agent import ask_agent, get_gemini_api_key, get_gemini_model
from nasa_client import NasaApiError, get_asteroids, get_solar_flares

# Load environment variables from .env.
load_dotenv()

# Configure the browser tab title, icon, and wide layout.
st.set_page_config(
    page_title="Space Weather & Asteroid AI Assistant",
    page_icon="🛰️",
    layout="wide",
)

# Color map for solar flare classes (cool/safe -> warm/intense).
FLARE_CLASS_COLORS = {
    "A": "#60a5fa",
    "B": "#34d399",
    "C": "#facc15",
    "M": "#fb923c",
    "X": "#ef4444",
    "Unknown": "#94a3b8",
}

SAMPLE_QUESTIONS = [
    "Is anything dangerous for satellites this week?",
    "Show me the strongest solar flares in the past 7 days.",
    "Are there any potentially hazardous asteroids approaching soon?",
    "Explain the difference between C, M, and X-class solar flares.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def escape_tildes(text: str) -> str:
    """Escape '~' so Markdown doesn't turn text between two tildes into strikethrough."""
    return text.replace("~", r"\~")


# ---------------------------------------------------------------------------
# Cached NASA API loaders (15-minute cache helps avoid DEMO_KEY rate limits)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def load_flares(start_str: str, end_str: str) -> list[dict]:
    """Cached wrapper around get_solar_flares."""
    return get_solar_flares(start_str, end_str)


@st.cache_data(ttl=900, show_spinner=False)
def load_asteroids(start_str: str, end_str: str) -> list[dict]:
    """Cached wrapper around get_asteroids."""
    return get_asteroids(start_str, end_str)


# ---------------------------------------------------------------------------
# Session state setup (persists chat history across Streamlit reruns)
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
if "pending_question" not in st.session_state:
    st.session_state["pending_question"] = None


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
today = date.today()

with st.sidebar:
    st.header("Controls")

    st.subheader("Solar Flare Range (DONKI)")
    flare_range = st.date_input(
        "Past/observed flares",
        value=(today - timedelta(days=6), today),
        max_value=today,
        key="flare_range",
    )

    st.subheader("Asteroid Range (NeoWs)")
    asteroid_range = st.date_input(
        "Close approaches",
        value=(today, today + timedelta(days=6)),
        key="asteroid_range",
    )

    if st.button("Refresh NASA Data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("API Status")

    nasa_key = os.getenv("NASA_API_KEY", "").strip()
    if nasa_key and nasa_key != "DEMO_KEY":
        st.success("NASA API Key: Personal key set")
    else:
        st.warning("NASA API Key: Using DEMO_KEY (rate-limited)")

    gemini_key = get_gemini_api_key()
    if gemini_key:
        st.success(f"Gemini API Key: Set ({get_gemini_model()})")
    else:
        st.error("Gemini API Key: Missing in .env")

    st.divider()
    st.subheader("Try Asking")
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample, key=f"sample_{idx}", width="stretch"):
            st.session_state["pending_question"] = sample


# Normalize date_input values (Streamlit returns a 1-tuple while user is picking).
if isinstance(flare_range, tuple) and len(flare_range) == 2:
    flare_start, flare_end = flare_range
else:
    flare_start, flare_end = today - timedelta(days=6), today

if isinstance(asteroid_range, tuple) and len(asteroid_range) == 2:
    asteroid_start, asteroid_end = asteroid_range
else:
    asteroid_start, asteroid_end = today, today + timedelta(days=6)


# ---------------------------------------------------------------------------
# Header & data loading
# ---------------------------------------------------------------------------
st.title("🛰️ Space Weather & Asteroid AI Assistant")
st.caption(
    "Live data from NASA DONKI (Solar Flares) and NASA NeoWs (Near-Earth Asteroids), "
    "powered by LangGraph + Gemini."
)

flares: list[dict] = []
asteroids: list[dict] = []
flare_error: str | None = None
asteroid_error: str | None = None

with st.spinner("Loading live data from NASA..."):
    try:
        flares = load_flares(flare_start.isoformat(), flare_end.isoformat())
    except (NasaApiError, ValueError) as exc:
        flare_error = str(exc)

    try:
        asteroids = load_asteroids(asteroid_start.isoformat(), asteroid_end.isoformat())
    except (NasaApiError, ValueError) as exc:
        asteroid_error = str(exc)


# ---------------------------------------------------------------------------
# Top KPI metrics row
# ---------------------------------------------------------------------------
strongest_flare_label = "None"
if flares:
    strongest = max(flares, key=lambda f: f["approx_flux_wm2"])
    strongest_flare_label = strongest["class_type"]

hazardous_count = sum(1 for a in asteroids if a["is_potentially_hazardous"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Solar Flares", len(flares), help=f"{flare_start} to {flare_end}")
col2.metric("Strongest Flare", strongest_flare_label)
col3.metric(
    "Near-Earth Asteroids",
    len(asteroids),
    help=f"{asteroid_start} to {asteroid_end}",
)
col4.metric("Potentially Hazardous", hazardous_count)

st.divider()


# ---------------------------------------------------------------------------
# Interactive Plotly charts in two tabs
# ---------------------------------------------------------------------------
tab_flares, tab_asteroids = st.tabs(["Solar Flares (DONKI)", "Asteroids (NeoWs)"])

with tab_flares:
    if flare_error:
        st.error(f"Could not load solar flares: {flare_error}")
    elif not flares:
        st.info(
            f"No solar flares were recorded between {flare_start} and {flare_end}. "
            "Try selecting a wider date range in the sidebar."
        )
    else:
        flares_df = pd.DataFrame(flares)
        flares_df["peak_dt"] = pd.to_datetime(flares_df["peak_time"], errors="coerce")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # Count flares per class in logical intensity order.
            class_order = ["A", "B", "C", "M", "X", "Unknown"]
            counts = (
                flares_df["class_letter"]
                .value_counts()
                .reindex(class_order, fill_value=0)
                .reset_index()
            )
            counts.columns = ["Class", "Count"]
            counts = counts[counts["Count"] > 0]

            fig_class = px.bar(
                counts,
                x="Class",
                y="Count",
                color="Class",
                color_discrete_map=FLARE_CLASS_COLORS,
                title="Solar Flares by Class",
                text="Count",
            )
            fig_class.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_class, width="stretch")

        with chart_col2:
            plot_df = flares_df[flares_df["approx_flux_wm2"] > 0].copy()
            fig_timeline = px.scatter(
                plot_df,
                x="peak_dt",
                y="approx_flux_wm2",
                color="class_letter",
                color_discrete_map=FLARE_CLASS_COLORS,
                log_y=True,
                title="Flare Intensity Timeline (Approx. Peak Flux)",
                labels={
                    "peak_dt": "Peak Time (UTC)",
                    "approx_flux_wm2": "Peak Flux (W/m², log scale)",
                    "class_letter": "Class",
                },
                hover_data=["class_type", "source_location", "active_region"],
            )
            fig_timeline.update_traces(marker=dict(size=11))
            fig_timeline.update_layout(height=350)
            st.plotly_chart(fig_timeline, width="stretch")

        with st.expander("View Solar Flare Data Table"):
            display_cols = [
                "class_type",
                "peak_time",
                "begin_time",
                "end_time",
                "source_location",
                "active_region",
                "link",
            ]
            st.dataframe(
                flares_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "link": st.column_config.LinkColumn("NASA Link", display_text="Open")
                },
            )

with tab_asteroids:
    if asteroid_error:
        st.error(f"Could not load asteroids: {asteroid_error}")
    elif not asteroids:
        st.info(
            f"No Near-Earth Asteroids were returned between {asteroid_start} and {asteroid_end}."
        )
    else:
        ast_df = pd.DataFrame(asteroids)
        ast_df["miss_distance_million_km"] = ast_df["miss_distance_km"] / 1_000_000
        ast_df["hazard_label"] = ast_df["is_potentially_hazardous"].map(
            {True: "Potentially Hazardous", False: "Not Hazardous"}
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fig_scatter = px.scatter(
                ast_df,
                x="miss_distance_million_km",
                y="diameter_avg_m",
                color="hazard_label",
                color_discrete_map={
                    "Potentially Hazardous": "#ef4444",
                    "Not Hazardous": "#38bdf8",
                },
                title="Miss Distance vs. Estimated Diameter",
                labels={
                    "miss_distance_million_km": "Miss Distance (million km)",
                    "diameter_avg_m": "Avg. Diameter (meters)",
                    "hazard_label": "Status",
                },
                hover_data=[
                    "name",
                    "close_approach_date",
                    "miss_distance_lunar",
                    "velocity_kmh",
                ],
            )
            fig_scatter.update_traces(marker=dict(size=10, opacity=0.85))
            fig_scatter.update_layout(height=350)
            st.plotly_chart(fig_scatter, width="stretch")

        with chart_col2:
            per_day = (
                ast_df.groupby("close_approach_date")
                .size()
                .reset_index(name="Count")
                .sort_values("close_approach_date")
            )
            fig_daily = px.bar(
                per_day,
                x="close_approach_date",
                y="Count",
                title="Asteroids per Day",
                labels={
                    "close_approach_date": "Close Approach Date",
                    "Count": "Number of Asteroids",
                },
                text="Count",
            )
            fig_daily.update_layout(height=350)
            st.plotly_chart(fig_daily, width="stretch")

        with st.expander("View Asteroid Data Table"):
            display_cols = [
                "name",
                "close_approach_date",
                "miss_distance_km",
                "miss_distance_lunar",
                "diameter_avg_m",
                "velocity_kmh",
                "is_potentially_hazardous",
                "jpl_url",
            ]
            st.dataframe(
                ast_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "jpl_url": st.column_config.LinkColumn("NASA JPL", display_text="Open")
                },
            )

st.divider()


# ---------------------------------------------------------------------------
# AI Chat Section (LangGraph + Gemini)
# ---------------------------------------------------------------------------
header_col, clear_col = st.columns([5, 1])
with header_col:
    st.subheader("Ask the Space Weather Agent")
with clear_col:
    if st.button("Clear Chat", width="stretch"):
        st.session_state["chat_history"] = []
        # New thread_id gives LangGraph a fresh conversation memory.
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.rerun()

if not gemini_key:
    st.info(
        "To enable the AI chat agent, copy `.env.example` to `.env`, add your "
        "`GEMINI_API_KEY`, and restart Streamlit. The charts above work right away "
        "with NASA data!"
    )

# Render all previous messages in the conversation.
for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(escape_tildes(message["content"]))
        else:
            st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("tools_used"):
            with st.expander("Tools used"):
                st.write(", ".join(f"`{name}`" for name in message["tools_used"]))

# Read input either from the chat box or from a sidebar sample button click.
user_input = st.chat_input(
    "Ask something like: Is anything dangerous for satellites this week?"
)
if st.session_state["pending_question"]:
    user_input = st.session_state["pending_question"]
    st.session_state["pending_question"] = None

if user_input:
    st.session_state["chat_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if not gemini_key:
            error_msg = (
                "I need a `GEMINI_API_KEY` in your `.env` file before I can answer "
                "questions. Please add it and restart the app."
            )
            st.warning(error_msg)
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": error_msg, "tools_used": []}
            )
        else:
            with st.spinner("Checking NASA data and thinking..."):
                try:
                    result = ask_agent(
                        user_input,
                        thread_id=st.session_state["thread_id"],
                    )
                    answer = result["answer"]
                    tools_used = result["tools_used"]
                except Exception as exc:
                    answer = (
                        f"Sorry, something went wrong while running the agent: {exc}\n\n"
                        "Double-check your `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`."
                    )
                    tools_used = []

            st.markdown(escape_tildes(answer))
            if tools_used:
                with st.expander("Tools used"):
                    st.write(", ".join(f"`{name}`" for name in tools_used))

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": answer,
                    "tools_used": tools_used,
                }
            )
