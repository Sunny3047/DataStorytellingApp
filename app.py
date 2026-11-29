
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Configuration constants

# Base URL of the JHU CSSE global time-series files on GitHub.
JHU_BASE_URL = (
    "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
    "csse_covid_19_data/csse_covid_19_time_series/"
)
CONFIRMED_URL = JHU_BASE_URL + "time_series_covid19_confirmed_global.csv"
DEATHS_URL = JHU_BASE_URL + "time_series_covid19_deaths_global.csv"

# Local fallback file (long format: Date, Country, Confirmed, Deaths[, Recovered]).
LOCAL_FALLBACK = Path(__file__).parent / "global_health_data.csv"

# Friendlier display names for a few JHU country labels.
COUNTRY_RENAMES = {
    "US": "United States",
    "Korea, South": "South Korea",
    "Korea, North": "North Korea",
    "Taiwan*": "Taiwan",
    "Burma": "Myanmar",
}

# Metric labels shown in the sidebar radio, mapped to DataFrame columns.
METRICS = {
    "Confirmed Cases": "Confirmed",
    "Confirmed Deaths": "Deaths",
    "Fatality Rate (%)": "Fatality Rate",
}

MAX_COUNTRIES = 5
DEFAULT_COUNTRIES = ["United States", "India", "Brazil", "Germany", "Japan"]

# Colour palette used across the whole dashboard.
BLUE = "#4060FF"
CYAN = "#2BDCFE"
PURPLE = "#C915FF"
NAVY = "#0B0061"

# Light tints of the palette for backgrounds and borders.
PAGE_BG = "#F6F8FF"      # very light blue
SIDEBAR_BG = "#EAFBFF"   # very light cyan
CARD_BG = "#FFFFFF"
BORDER = "#D6DDFF"       # soft blue border
MUTED_TEXT = "#4A4A8A"   # softer navy for captions

# Country colours (max 5 countries): the four palette colours plus a light blue tint.
COLOR_SEQUENCE = [BLUE, PURPLE, CYAN, NAVY, "#8FA0FF"]

# Data loading

@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def load_jhu_series(url: str, value_name: str) -> pd.DataFrame:
    """Download one JHU wide-format time-series file and reshape it to long format."""
    # .copy() de-fragments the very wide frame (one column per day).
    wide = pd.read_csv(url).copy()

    # Drop columns we don't need and roll provinces/states up to country level.
    wide = wide.drop(columns=["Province/State", "Lat", "Long"], errors="ignore").copy()
    wide = wide.groupby("Country/Region", as_index=False).sum(numeric_only=True)

    # Wide -> long: one row per (country, date).
    long = wide.melt(id_vars="Country/Region", var_name="Date", value_name=value_name)
    long = long.rename(columns={"Country/Region": "Country"})
    long["Date"] = pd.to_datetime(long["Date"], format="%m/%d/%y")
    return long


@st.cache_data(ttl=60 * 60 * 24, show_spinner="Loading COVID-19 data from JHU CSSE…")
def load_data() -> tuple[pd.DataFrame, str]:
    """Load confirmed cases and deaths, preferring the live JHU source."""
    try:
        confirmed = load_jhu_series(CONFIRMED_URL, "Confirmed")
        deaths = load_jhu_series(DEATHS_URL, "Deaths")
        df = confirmed.merge(deaths, on=["Country", "Date"], how="inner")
        return df, "JHU CSSE COVID-19 Data Repository (live from GitHub)"
    except Exception as remote_error:  # noqa: BLE001 - we want any failure here
        # Remote load failed: try the local CSV so the app still works offline.
        if LOCAL_FALLBACK.exists():
            df = pd.read_csv(LOCAL_FALLBACK, parse_dates=["Date"])
            df = df[["Date", "Country", "Confirmed", "Deaths"]]
            return df, f"Local file '{LOCAL_FALLBACK.name}' (JHU source unavailable)"
        raise RuntimeError(
            f"Could not load data from JHU ({remote_error}) and no local "
            f"fallback file '{LOCAL_FALLBACK.name}' was found."
        ) from remote_error

# Data cleaning / processing

@st.cache_data(show_spinner=False)
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data and derive daily and rate metrics."""
    df = df.copy()
    df["Country"] = df["Country"].replace(COUNTRY_RENAMES)

    # Remove duplicates and make sure rows are in chronological order per country.
    df = df.drop_duplicates(subset=["Country", "Date"]).sort_values(["Country", "Date"])

    # Cumulative counts: forward-fill gaps within each country, then zeros.
    for col in ["Confirmed", "Deaths"]:
        df[col] = df.groupby("Country")[col].ffill().fillna(0)

    # Daily new values. JHU occasionally revises totals downward, which would
    # produce negative "new" counts; those are clipped to 0.
    grouped = df.groupby("Country")
    df["New Confirmed"] = grouped["Confirmed"].diff().fillna(df["Confirmed"]).clip(lower=0)
    df["New Deaths"] = grouped["Deaths"].diff().fillna(df["Deaths"]).clip(lower=0)

    # Case fatality rate (%). Avoid divide-by-zero before the first case.
    df["Fatality Rate"] = (df["Deaths"] / df["Confirmed"].where(df["Confirmed"] > 0)) * 100

    return df.reset_index(drop=True)


def filter_data(
    df: pd.DataFrame, countries: list[str], start: date, end: date
) -> pd.DataFrame:
    """Return only the rows for the selected countries inside the date range."""
    mask = (
        df["Country"].isin(countries)
        & (df["Date"] >= pd.Timestamp(start))
        & (df["Date"] <= pd.Timestamp(end))
    )
    return df.loc[mask].copy()

# Visualisations and summaries

def style_figure(fig):
    """Apply the light palette theme to a Plotly figure so it is readable in any mode."""
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=NAVY, family="sans-serif"),
        hoverlabel=dict(bgcolor=CARD_BG, font_color=NAVY, bordercolor=BLUE),
        legend=dict(font=dict(color=NAVY)),
    )
    fig.update_xaxes(gridcolor="#E6EAFF", linecolor=BORDER, tickfont=dict(color=NAVY),
                     title_font=dict(color=NAVY))
    fig.update_yaxes(gridcolor="#E6EAFF", linecolor=BORDER, tickfont=dict(color=NAVY),
                     title_font=dict(color=NAVY), zerolinecolor=BORDER)
    return fig


def plot_trends(df: pd.DataFrame, metric_label: str, view: str, color_map: dict):
    """Build an interactive Plotly line chart of the selected metric over time."""
    base_col = METRICS[metric_label]

    if base_col == "Fatality Rate":
        y_col, y_title = "Fatality Rate", "Fatality rate (%)"
    elif view == "Daily new":
        # Smooth daily values with a 7-day rolling mean so the trend is readable.
        y_col = f"New {base_col} (7-day avg)"
        df = df.copy()
        df[y_col] = df.groupby("Country")[f"New {base_col}"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
        y_title = f"New {base_col.lower()} per day (7-day average)"
    else:
        y_col, y_title = base_col, f"Cumulative {base_col.lower()}"

    fig = px.line(
        df,
        x="Date",
        y=y_col,
        color="Country",
        color_discrete_map=color_map,
        labels={y_col: y_title, "Date": ""},
        template="plotly_white",
    )
    fig.update_traces(line=dict(width=2.5))
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        margin=dict(l=10, r=10, t=40, b=10),
        height=450,
        yaxis_title=y_title,
    )
    hover_fmt = ":.2f}%" if base_col == "Fatality Rate" else ":,.0f}"
    fig.update_traces(hovertemplate="%{y" + hover_fmt)
    return style_figure(fig)

def build_summary_table(df: pd.DataFrame, countries: list[str], metric_label: str) -> pd.DataFrame:
    """Create the cumulative summary table at the latest available date."""
    latest_date = df["Date"].max()
    latest = df[(df["Country"].isin(countries)) & (df["Date"] == latest_date)]

    table = latest[["Country", "Confirmed", "Deaths", "Fatality Rate"]].rename(
        columns={
            "Confirmed": "Total Confirmed",
            "Deaths": "Total Deaths",
            "Fatality Rate": "Fatality Rate (%)",
        }
    )
    sort_col = {
        "Confirmed": "Total Confirmed",
        "Deaths": "Total Deaths",
        "Fatality Rate": "Fatality Rate (%)",
    }[METRICS[metric_label]]
    return table.sort_values(sort_col, ascending=False).reset_index(drop=True)


def style_summary_table(table: pd.DataFrame):
    """Format the summary table with thousands separators and palette colours."""
    return (
        table.style.format(
            {"Total Confirmed": "{:,.0f}", "Total Deaths": "{:,.0f}", "Fatality Rate (%)": "{:.2f}%"}
        )
        .hide(axis="index")
        .set_properties(**{"background-color": CARD_BG, "color": NAVY})
        .set_table_styles(
            [{"selector": "th", "props": [("background-color", BLUE), ("color", "white"),
                                          ("font-weight", "600")]}]
        )
    )


def compute_7day_average(df: pd.DataFrame, countries: list[str], end: date, measure: str) -> pd.DataFrame:
    """Average the new daily metric over the 7 days ending on ``end``."""
    start = pd.Timestamp(end) - timedelta(days=6)
    window = filter_data(df, countries, start.date(), end)
    col = f"New {measure}"
    avg = (
        window.groupby("Country", as_index=False)[col]
        .mean()
        .rename(columns={col: "7-Day Average"})
        .sort_values("7-Day Average", ascending=False)
    )
    return avg


def plot_7day_bar(avg: pd.DataFrame, measure: str, color_map: dict):
    """Bar chart comparing the 7-day average of new daily cases or deaths."""
    label = "New cases per day" if measure == "Confirmed" else "New deaths per day"
    fig = px.bar(
        avg,
        x="Country",
        y="7-Day Average",
        color="Country",
        color_discrete_map=color_map,
        text_auto=",.0f",
        labels={"7-Day Average": label, "Country": ""},
        template="plotly_white",
    )
    fig.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=20, b=10))
    fig.update_traces(
        hovertemplate="%{x}: %{y:,.1f}<extra></extra>",
        textfont_color=NAVY,
        textposition="outside",
        cliponaxis=False,
    )
    return style_figure(fig)


def apply_styling() -> None:
    """Inject CSS that forces a light, palette-based look (works even if the browser is in dark mode)."""
    css = f"""
    <style>
        /* Page and sidebar backgrounds */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {PAGE_BG} !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
            background-color: {SIDEBAR_BG} !important;
            border-right: 1px solid {BORDER};
        }}
        .block-container {{padding-top: 2rem; max-width: 1200px;}}

        /* All general text in dark navy so it is readable on light backgrounds */
        .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
        .stApp [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p,
        [data-testid="stHeader"] button, [data-testid="stToolbar"] * {{
            color: {NAVY} !important;
        }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
            color: {MUTED_TEXT} !important;
        }}
        .stApp h1 {{color: {NAVY} !important;}}
        .stApp h2 {{
            margin-top: 1.5rem;
            border-bottom: 3px solid;
            border-image: linear-gradient(90deg, {BLUE}, {CYAN}, {PURPLE}) 1;
            padding-bottom: 0.3rem;
        }}
        hr {{border-color: {BORDER} !important;}}
        [data-testid="stTooltipIcon"] svg {{stroke: {NAVY} !important; color: {NAVY} !important;}}

        /* Metric cards: white cards with a coloured accent on the left */
        div[data-testid="stMetric"] {{
            background: {CARD_BG}; border: 1px solid {BORDER};
            border-left: 6px solid {BLUE};
            border-radius: 10px; padding: 12px 16px;
            box-shadow: 0 2px 6px rgba(11, 0, 97, 0.06);
        }}
        div[data-testid="stColumn"]:nth-of-type(2) div[data-testid="stMetric"] {{border-left-color: {CYAN};}}
        div[data-testid="stColumn"]:nth-of-type(3) div[data-testid="stMetric"] {{border-left-color: {PURPLE};}}
        div[data-testid="stColumn"]:nth-of-type(4) div[data-testid="stMetric"] {{border-left-color: {NAVY};}}
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
            color: {MUTED_TEXT} !important;
            white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
            color: {NAVY} !important;
            /* Show the full number: no "..." cut-off, and shrink text on narrower screens */
            overflow: visible !important; text-overflow: clip !important; white-space: nowrap !important;
            font-size: clamp(1.2rem, 1.9vw, 2.1rem) !important;
        }}

        /* Multiselect box, its dropdown list and the selected-country tags */
        [data-testid="stMultiSelect"] [role="group"] {{
            background-color: {CARD_BG} !important; border: 1px solid {BORDER} !important;
            color: {NAVY} !important;
        }}
        [data-testid="stMultiSelect"] input {{color: {NAVY} !important;}}
        [data-testid="stMultiSelect"] button {{color: {NAVY} !important;}}
        [data-testid="stMultiSelect"] [data-tag] {{background-color: {BLUE} !important; color: #FFFFFF !important;}}
        [data-testid="stMultiSelect"] [data-tag] * {{color: #FFFFFF !important;}}
        [data-testid="stMultiSelectDropdown"] {{
            background-color: {CARD_BG} !important; border: 1px solid {BORDER} !important;
        }}
        [data-testid="stMultiSelectDropdown"] [role="option"],
        [data-testid="stMultiSelectDropdown"] [role="option"] * {{color: {NAVY} !important;}}
        [data-testid="stMultiSelectDropdown"] [role="option"][data-focused="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"]:hover {{background-color: {SIDEBAR_BG} !important;}}

        /* Radio buttons: white circle, blue when selected */
        [data-testid="stRadioOption"] > div > div:first-child {{
            background-color: {CARD_BG} !important; border: 2px solid {BORDER} !important;
        }}
        [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
            background-color: {BLUE} !important; border-color: {BLUE} !important;
        }}

        /* Date slider: blue handles and blue selected range */
        [data-testid="stSlider"] [role="group"] > div > div[data-rac] {{
            background-color: {BLUE} !important; box-shadow: none !important;
        }}
        [data-testid="stSlider"] [role="group"] > div > div[data-rac]:focus-within {{
            box-shadow: 0 0 0 5px rgba(64, 96, 255, 0.25) !important;
        }}
        [data-testid="stSlider"] [role="group"] > div > div:first-child {{
            filter: hue-rotate(237deg) saturate(1.4);   /* turns the default red range into palette blue */
        }}
        [data-testid="stSliderThumbValue"] p, [data-testid="stSliderTickBar"] p {{color: {BLUE} !important;}}

        /* Sidebar collapse arrow */
        [data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] * {{color: {NAVY} !important;}}

        /* Summary table */
        [data-testid="stTable"] table {{
            border-collapse: collapse; width: 100%; background: {CARD_BG};
            border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden;
        }}
        [data-testid="stTable"] th, [data-testid="stTable"] td {{
            border-bottom: 1px solid {BORDER} !important; padding: 8px 12px !important;
        }}
        [data-testid="stTable"], [data-testid="stTable"] * {{border-color: {BORDER} !important;}}
        [data-testid="stTable"] td {{color: {NAVY} !important; background: {CARD_BG} !important;}}
        [data-testid="stTable"] th {{color: #FFFFFF !important; background: {BLUE} !important;}}

        /* Download button */
        [data-testid="stDownloadButton"] button {{
            background-color: {BLUE} !important; border: none !important;
        }}
        [data-testid="stDownloadButton"] button p {{color: #FFFFFF !important;}}
        [data-testid="stDownloadButton"] button:hover {{background-color: {PURPLE} !important;}}

        /* Warning / error boxes */
        [data-testid="stAlert"] {{background-color: #FFFFFF !important; border: 1px solid {PURPLE};}}
        [data-testid="stAlert"] p {{color: {NAVY} !important;}}

        /* Plotly chart containers */
        [data-testid="stPlotlyChart"] {{
            background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 10px; padding: 6px;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# Main application

def main() -> None:
    """Lay out the dashboard and wire the widgets to the data."""
    st.set_page_config(page_title="COVID-19 Global Trends", page_icon="📈", layout="wide")
    apply_styling()

    st.title("COVID-19 Global Trends Dashboard")
    st.caption("Explore and compare confirmed cases, deaths and fatality rates across countries.")

    # Load and clean data (cached)
    try:
        raw, source = load_data()
        data = clean_data(raw)
    except Exception as err:  # noqa: BLE001
        st.error(f"Unable to load the dataset: {err}")
        st.stop()

    all_countries = sorted(data["Country"].unique())
    min_date = data["Date"].min().date()
    max_date = data["Date"].max().date()

    # Section 1: Country selector (sidebar)
    with st.sidebar:
        st.header("Controls")
        defaults = [c for c in DEFAULT_COUNTRIES if c in all_countries][:3] or all_countries[:3]
        countries = st.multiselect(
            f"Countries to compare (1–{MAX_COUNTRIES})",
            options=all_countries,
            default=defaults,
            max_selections=MAX_COUNTRIES,
            help="Type to search. You can compare up to five countries.",
        )
        metric_label = st.radio("Metric", list(METRICS.keys()), index=0)

        is_rate = METRICS[metric_label] == "Fatality Rate"
        view = st.radio(
            "Trend view",
            ["Cumulative", "Daily new"],
            horizontal=True,
            disabled=is_rate,
            help="Daily values are smoothed with a 7-day rolling average. "
                 "Not applicable to fatality rate.",
        )

        st.divider()
        st.caption(f"**Source:** {source}")
        st.caption(f"Data covers {min_date:%b %d, %Y} – {max_date:%b %d, %Y}.")

    # Input validation
    if not countries:
        st.warning("Please select at least one country in the sidebar to display the dashboard.")
        st.stop()

    # Fixed colour for each selected country, reused by both charts.
    color_map = {c: COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)] for i, c in enumerate(countries)}

    # Headline metrics at the latest date
    latest = data[(data["Country"].isin(countries)) & (data["Date"] == data["Date"].max())]
    total_conf, total_deaths = latest["Confirmed"].sum(), latest["Deaths"].sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Countries selected", len(countries))
    k2.metric("Total confirmed", f"{total_conf:,.0f}")
    k3.metric("Total deaths", f"{total_deaths:,.0f}")
    k4.metric("Combined fatality rate", f"{(total_deaths / total_conf * 100) if total_conf else 0:.2f}%")

    # Section 2: Trend visualisation
    st.header(f"Trend: {metric_label}")
    start_date, end_date = st.slider(
        "Date range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="MMM DD, YYYY",
    )

    if start_date >= end_date:
        st.warning("The start date must be before the end date. Please widen the date range.")
        st.stop()

    filtered = filter_data(data, countries, start_date, end_date)
    if filtered.empty:
        st.warning("No data is available for this selection. Try a different date range.")
        st.stop()

    st.plotly_chart(plot_trends(filtered, metric_label, view, color_map), width="stretch", theme=None)
    st.caption(
        f"Showing {start_date:%b %d, %Y} – {end_date:%b %d, %Y}. "
        "Hover for exact values; drag on the chart to zoom, double-click to reset."
    )

    # Sections 3 & 4 side by side
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.header("Summary Table")
        summary = build_summary_table(data, countries, metric_label)
        st.table(style_summary_table(summary))
        st.caption(
            f"Cumulative totals as of {max_date:%b %d, %Y}, "
            f"sorted by {metric_label.lower()} (highest first)."
        )
        st.download_button(
            "Download filtered data (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="covid_filtered.csv",
            mime="text/csv",
        )

    with right:
        st.header("Comparative Analysis")
        # Default the measure to deaths if the user is looking at deaths.
        default_measure = 1 if METRICS[metric_label] == "Deaths" else 0
        measure_label = st.radio(
            "New daily metric",
            ["New cases", "New deaths"],
            index=default_measure,
            horizontal=True,
        )
        measure = "Confirmed" if measure_label == "New cases" else "Deaths"

        avg = compute_7day_average(data, countries, end_date, measure)
        if avg.empty or avg["7-Day Average"].isna().all():
            st.warning("Not enough data to compute a 7-day average for this window.")
        else:
            st.plotly_chart(plot_7day_bar(avg, measure, color_map), width="stretch", theme=None)
            window_start = pd.Timestamp(end_date) - timedelta(days=6)
            st.caption(
                f"Average of {measure_label.lower()} per day over the 7 days ending "
                f"{end_date:%b %d, %Y} (from {window_start:%b %d}). "
                "Move the end of the date slider to change the window."
            )


if __name__ == "__main__":
    main()
