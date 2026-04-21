"""
src/utils.py
============
Reusable chart builders and formatting helpers for WarRipple Global.
All functions return Plotly figures — no Streamlit calls inside.
"""

import plotly.express as px
import plotly.graph_objects as go

from src.config import (
    COLOR_ACCENT,
    COLOR_HIGH,
    COLOR_LOW,
    COLOR_MEDIUM,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)

# ── Colour helpers ─────────────────────────────────────────────────────────────

def risk_color(score: float) -> str:
    """Return the hex colour string for a given risk score."""
    if score >= RISK_HIGH_THRESHOLD:
        return COLOR_HIGH
    if score >= RISK_MEDIUM_THRESHOLD:
        return COLOR_MEDIUM
    return COLOR_LOW


def badge_class(score: float) -> str:
    """Return the CSS badge class name for a given risk score."""
    if score >= RISK_HIGH_THRESHOLD:
        return "badge-high"
    if score >= RISK_MEDIUM_THRESHOLD:
        return "badge-medium"
    return "badge-low"


# ── Charts ─────────────────────────────────────────────────────────────────────

_DARK_BG    = "#161b22"
_PLOT_BG    = "#0d1117"
_GRID_COLOR = "#21262d"
_FONT_COLOR = "#e6edf3"
_FONT_FAMILY = "Inter, sans-serif"


def _base_layout(**kwargs) -> dict:
    """Base Plotly layout tokens for every chart."""
    return dict(
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(color=_FONT_COLOR, family=_FONT_FAMILY),
        **kwargs,
    )


def build_gauge(score: float, title: str = "Country Risk Score") -> go.Figure:
    """Gauge chart for the composite risk score (0–10).

    Args:
        score: Risk score in [0, 10].
        title: Chart title label.

    Returns:
        Plotly Figure.
    """
    color = risk_color(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"color": color, "size": 48, "family": "Inter"}},
        title={"text": title, "font": {"size": 13, "color": "#8b949e"}},
        gauge={
            "axis": {"range": [0, 10], "tickcolor": "#30363d", "tickfont": {"color": "#8b949e"}},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": _DARK_BG,
            "bordercolor": "#30363d",
            "steps": [
                {"range": [0,   3.5], "color": _PLOT_BG},
                {"range": [3.5, 6.5], "color": _DARK_BG},
                {"range": [6.5, 10],  "color": "#1c1620"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "value": score},
        },
    ))
    fig.update_layout(height=260, margin=dict(t=50, b=10, l=20, r=20), **_base_layout())
    return fig


def build_prob_bar(
    labels: list[str],
    probs: list[float],
    title: str,
    colors: list[str],
) -> go.Figure:
    """Horizontal probability bar chart for classifier confidence.

    Args:
        labels: Class label strings.
        probs:  Probability values (0–1).
        title:  Chart title.
        colors: Bar colors per label.

    Returns:
        Plotly Figure.
    """
    fig = px.bar(
        x=labels,
        y=[round(p * 100, 1) for p in probs],
        title=title,
        color=labels,
        color_discrete_sequence=colors,
        labels={"x": "", "y": "Probability (%)"},
    )
    fig.update_layout(
        height=210, showlegend=False,
        margin=dict(t=40, b=10, l=10, r=10),
        yaxis_range=[0, 100],
        title_font_size=12,
        **_base_layout(),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=_GRID_COLOR)
    return fig


def build_dependency_bar(
    oil: float, trade: float, food: float, fert: float, country: str
) -> go.Figure:
    """Grouped bar chart showing a country's dependency on Russia/Ukraine by category.

    Args:
        oil:     Russian oil/gas dependency [0-1].
        trade:   Trade exposure [0-1].
        food:    Ukrainian wheat/food dependency [0-1].
        fert:    Russian fertilizer dependency [0-1].
        country: Country name for the chart title.

    Returns:
        Plotly Figure.
    """
    categories = ["Russian Oil/Gas", "Trade Exposure", "Wheat/Food", "Fertilizer"]
    values     = [oil * 100, trade * 100, food * 100, fert * 100]
    colors     = [COLOR_HIGH, COLOR_ACCENT, COLOR_LOW, COLOR_MEDIUM]

    fig = go.Figure()
    for cat, val, col in zip(categories, values, colors):
        fig.add_trace(go.Bar(
            name=cat, x=[cat], y=[round(val)],
            marker_color=col,
            marker_line_color="#30363d",
            marker_line_width=1,
        ))
    fig.update_layout(
        title=f"{country} — Dependency on Russia/Ukraine (%)",
        title_font_size=12,
        height=230,
        yaxis=dict(range=[0, 100], title="%", gridcolor=_GRID_COLOR),
        margin=dict(t=45, b=10, l=10, r=10),
        barmode="group",
        showlegend=False,
        **_base_layout(),
    )
    return fig


def build_radar(
    oil: float, trade: float, food: float, fert: float, composite: float
) -> go.Figure:
    """Radar/spider chart for the five dependency dimensions.

    Args:
        oil, trade, food, fert: Dependency scores [0-1].
        composite: Weighted composite score [0-1].

    Returns:
        Plotly Figure.
    """
    cats = ["Energy", "Trade", "Food", "Fertilizer", "Composite"]
    vals = [oil, trade, food, fert, composite]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]],
        theta=cats + [cats[0]],
        fill="toself",
        fillcolor="rgba(88,166,255,0.15)",
        line_color=COLOR_ACCENT,
        name="Dependency",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=_GRID_COLOR, color="#8b949e"),
            angularaxis=dict(color=_FONT_COLOR),
            bgcolor=_DARK_BG,
        ),
        height=280,
        margin=dict(t=20, b=20, l=40, r=40),
        showlegend=False,
        **_base_layout(),
    )
    return fig


def build_choropleth(country_scores: dict[str, float]) -> go.Figure:
    """World choropleth map colored by country risk score.

    Args:
        country_scores: Mapping of ISO-3 country code -> risk score.

    Returns:
        Plotly Figure.
    """
    df_map = [
        {"iso": iso, "score": score}
        for iso, score in country_scores.items()
    ]
    import pandas as pd
    df = pd.DataFrame(df_map)

    fig = px.choropleth(
        df,
        locations="iso",
        color="score",
        color_continuous_scale=[
            [0.0,  "#0d1117"],
            [0.35, "#2ed573"],
            [0.65, "#ffa502"],
            [1.0,  "#ff4757"],
        ],
        range_color=[0, 10],
        labels={"score": "Risk Score"},
        hover_data={"iso": True, "score": True},
    )
    fig.update_geos(
        bgcolor=_PLOT_BG,
        landcolor="#21262d",
        oceancolor=_PLOT_BG,
        showocean=True,
        showcoastlines=True,
        coastlinecolor="#30363d",
        showframe=False,
        projection_type="natural earth",
    )
    fig.update_layout(
        height=420,
        margin=dict(t=20, b=10, l=0, r=0),
        coloraxis_colorbar=dict(
            title="Risk Score",
            tickfont_color=_FONT_COLOR,
            title_font_color=_FONT_COLOR,
        ),
        **_base_layout(),
    )
    return fig


def build_energy_timeline() -> go.Figure:
    """Static Brent crude + TTF gas price timeline for 2022 (Russia-Ukraine war onset)."""
    import pandas as pd
    timeline = pd.DataFrame({
        "Month":           ["Feb 2022", "Mar 2022", "Apr 2022", "May 2022", "Jun 2022", "Jul 2022", "Aug 2022"],
        "Brent (USD/bbl)": [93, 118, 104, 112, 122, 105, 100],
        "TTF Gas (€/MWh)": [80, 120, 110,  95, 155, 175, 320],
    })
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timeline["Month"], y=timeline["Brent (USD/bbl)"],
        mode="lines+markers", name="Brent (USD/bbl)",
        line=dict(color=COLOR_HIGH, width=2.5), marker_size=8,
    ))
    fig.add_trace(go.Scatter(
        x=timeline["Month"], y=timeline["TTF Gas (€/MWh)"],
        mode="lines+markers", name="TTF Gas (€/MWh)",
        line=dict(color=COLOR_MEDIUM, width=2.5), marker_size=8,
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=20, b=10, l=10, r=10),
        yaxis_gridcolor=_GRID_COLOR,
        xaxis_showgrid=False,
        legend=dict(bgcolor=_DARK_BG, bordercolor="#30363d"),
        **_base_layout(),
    )
    return fig
