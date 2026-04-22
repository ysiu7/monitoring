"""Detail View dla modeli uplift z podziałem input-time / outcome-time."""

import dash
from dash import html, dcc, Input, Output, callback, MATCH, ctx
import plotly.graph_objects as go

from theme import C, FONT, plot_defaults
from ui import (
    kpi_card,
    section_header,
    graph_card,
    drift_table,
    fig_feature_dist,
    card,
)

monitors = {}


def register_monitors(_monitors: dict):
    global monitors
    monitors = _monitors


def render_uplift_view(model_name: str, mon) -> html.Div:
    sin = mon.summary_input
    sout = mon.summary_outcome
    features = mon.features

    return html.Div(
        [
            html.Div(
                style={"marginBottom": "20px"},
                children=[
                    html.H2(
                        model_name,
                        style={
                            "color": C["text"],
                            "fontSize": "20px",
                            "fontWeight": "700",
                            "margin": "0 0 4px",
                        },
                    ),
                    html.P(
                        mon.cfg.get("description", ""),
                        style={
                            "color": C["text_faint"],
                            "fontSize": "13px",
                            "margin": "0",
                        },
                    ),
                ],
            ),
            section_header("1. Znane w momencie scoringu", color=C["purple"]),
            html.Div(
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
                children=[
                    kpi_card(
                        "Drift cech",
                        sin.get("n_drifted", 0),
                        fmt="{:.0f}",
                        unit=f"/{sin.get('n_features', 0)}",
                        alert=sin.get("n_drifted", 0) > 0,
                    ),
                    kpi_card(
                        "KS uplift score",
                        sin.get("score_drift", {}).get("ks_stat"),
                        alert=sin.get("score_drift", {}).get("drift", False),
                    ),
                    kpi_card(
                        "Score mean",
                        sin.get("score_mean_cur"),
                        ref_value=sin.get("score_mean_ref"),
                    ),
                    kpi_card(
                        "Share >= threshold",
                        sin.get("share_above_threshold_cur"),
                        ref_value=sin.get("share_above_threshold_ref"),
                    ),
                    kpi_card(
                        "Recommended treat",
                        sin.get("recommended_treat_cur"),
                        ref_value=sin.get("recommended_treat_ref"),
                        fmt="{:.0f}",
                    ),
                    kpi_card(
                        "Recommended control",
                        sin.get("recommended_control_cur"),
                        ref_value=sin.get("recommended_control_ref"),
                        fmt="{:.0f}",
                    ),
                    kpi_card(
                        "Volume current",
                        sin.get("volume_cur"),
                        fmt="{:.0f}",
                    ),
                    kpi_card(
                        "Missing rate",
                        sin.get("missing_rate_cur"),
                    ),
                ],
            ),
            section_header("2. Po domknięciu okna obserwacji", color=C["secondary"]),
            html.Div(
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
                children=[
                    kpi_card(
                        "Outcome coverage",
                        sout.get("outcome_coverage_cur"),
                        ref_value=sout.get("outcome_coverage_ref"),
                    ),
                    kpi_card(
                        "Observed outcome",
                        sout.get("observed_outcome_rate"),
                        alert="low observed outcome" in sout.get("alerts", []),
                    ),
                    kpi_card(
                        "Realized treatment",
                        sout.get("realized_treatment_rate"),
                    ),
                    kpi_card(
                        "Policy treat outcome",
                        sout.get("policy_treat_outcome_rate"),
                    ),
                    kpi_card(
                        "Policy ctrl outcome",
                        sout.get("policy_control_outcome_rate"),
                    ),
                    kpi_card(
                        "Realized policy gap",
                        sout.get("realized_policy_gap"),
                    ),
                    kpi_card(
                        "Policy treat share",
                        sout.get("policy_treat_share_cur"),
                        ref_value=sout.get("policy_treat_share_ref"),
                    ),
                ],
            ),
            section_header("Analiza input-time", color=C["purple"]),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "16px",
                },
                children=[
                    graph_card(fig_score_distribution(mon)),
                    graph_card(fig_score_quantiles(mon)),
                ],
            ),
            section_header("Analiza outcome-time", color=C["secondary"]),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "16px",
                },
                children=[
                    graph_card(fig_outcome_by_decile(mon)),
                    graph_card(fig_treatment_by_decile(mon)),
                ],
            ),
            section_header("Dlaczego usunięto klasyczne uplift KPI", color=C["warn"]),
            card(
                html.Div(
                    style={
                        "padding": "16px 20px",
                        "color": C["text_dim"],
                        "fontSize": "13px",
                        "lineHeight": "1.6",
                    },
                    children=[
                        html.P(
                            "ATE, Uplift@K, Qini i CR treat/control nie są tu liczone "
                            "dla bieżącego ruchu online, bo po wdrożeniu polityki progowej "
                            "nie obserwujemy kontrfaktycznych wyników dla całej populacji."
                        ),
                        html.P(
                            "Zamiast tego sekcja input-time monitoruje drift cech i score, "
                            "a sekcja outcome-time pokazuje tylko metryki obserwowalne "
                            "po zamknięciu okna obserwacji."
                        ),
                    ],
                )
            ),
            section_header("Data drift", color=C["warn"]),
            graph_card(fig_drift_bars(mon)),
            html.Div(
                style={"marginTop": "16px"},
                children=[
                    html.Label(
                        "Inspekcja rozkładu cechy",
                        style={
                            "color": C["text_faint"],
                            "fontSize": "11px",
                            "textTransform": "uppercase",
                            "letterSpacing": "0.08em",
                            "fontFamily": FONT["mono"],
                        },
                    ),
                    dcc.Dropdown(
                        id={"type": "uplift-feat-dropdown", "model": model_name},
                        options=[{"label": f, "value": f} for f in features],
                        value=features[0],
                        clearable=False,
                        style={
                            "background": C["surface2"],
                            "color": "#000",
                            "border": f"1px solid {C['border']}",
                            "borderRadius": "6px",
                            "width": "300px",
                            "marginTop": "8px",
                        },
                    ),
                    html.Div(
                        id={"type": "uplift-feat-out", "model": model_name},
                        style={"marginTop": "12px"},
                    ),
                ],
            ),
            section_header("Tabela driftu", color=C["warn"]),
            drift_table(mon.drift_stats),
        ]
    )


@callback(
    Output({"type": "uplift-feat-out", "model": MATCH}, "children"),
    Input({"type": "uplift-feat-dropdown", "model": MATCH}, "value"),
    prevent_initial_call=False,
)
def update_feature_dist_uplift(feature):
    triggered = ctx.triggered_id
    if not triggered:
        return dash.no_update

    model_name = triggered["model"]
    mon = monitors.get(model_name)

    if mon is None or feature is None:
        return dash.no_update

    fig = fig_feature_dist(
        mon.ref_df,
        mon.cur_df,
        feature,
        mon.drift_stats.get(feature, {}),
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def fig_score_distribution(mon):
    fig = go.Figure()

    for scores, color, label in [
        (mon.score_treat_cur, C["purple"], "Treat current"),
        (mon.score_ctrl_cur, C["secondary"], "Ctrl current"),
        (mon.score_treat_ref, C["primary"], "Treat ref"),
        (mon.score_ctrl_ref, C["text_dim"], "Ctrl ref"),
    ]:
        fig.add_trace(
            go.Histogram(
                x=scores,
                name=label,
                opacity=0.60,
                marker_color=color,
                nbinsx=35,
                histnorm="probability density",
            )
        )

    fig.update_layout(
        **plot_defaults("Rozkład uplift score", 320),
        barmode="overlay",
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=-0.30,
            font=dict(size=10),
        ),
    )
    return fig


def fig_score_quantiles(mon):
    sin = mon.summary_input
    x = ["Q10", "Q50", "Q90"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Referencja",
            x=x,
            y=[
                sin.get("score_q10_ref"),
                sin.get("score_q50_ref"),
                sin.get("score_q90_ref"),
            ],
            marker_color=C["primary"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Current",
            x=x,
            y=[
                sin.get("score_q10_cur"),
                sin.get("score_q50_cur"),
                sin.get("score_q90_cur"),
            ],
            marker_color=C["purple"],
        )
    )

    fig.update_layout(
        **plot_defaults("Kwantyle uplift score", 320),
        barmode="group",
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.22),
    )
    return fig


def fig_outcome_by_decile(mon):
    df = mon.closed_decile_df

    fig = go.Figure(
        go.Bar(
            x=df["decile"],
            y=df["outcome_rate"],
            marker_color=C["secondary"],
            text=[f"{v:.3f}" for v in df["outcome_rate"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        **plot_defaults("Observed outcome by score decile", 320),
        xaxis_title="Decyl",
        yaxis_title="Outcome rate",
    )
    return fig


def fig_treatment_by_decile(mon):
    df = mon.closed_decile_df

    fig = go.Figure(
        go.Scatter(
            x=df["decile"],
            y=df["treatment_rate"],
            mode="lines+markers",
            line=dict(color=C["purple"], width=2),
            marker=dict(size=7),
            name="Treatment rate",
        )
    )
    fig.update_layout(
        **plot_defaults("Realized treatment by score decile", 320),
        xaxis_title="Decyl",
        yaxis_title="Treatment rate",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def fig_drift_bars(mon):
    feats = list(mon.drift_stats.keys())
    stats = [mon.drift_stats[f]["ks_stat"] for f in feats]
    colors = [
        C["accent"] if mon.drift_stats[f]["drift"] else C["secondary"] for f in feats
    ]
    texts = [f"p={mon.drift_stats[f]['p_value']:.3f}" for f in feats]

    fig = go.Figure(
        go.Bar(
            x=feats,
            y=stats,
            marker_color=colors,
            text=texts,
            textposition="outside",
            textfont=dict(size=11, color=C["text_dim"]),
        )
    )
    fig.update_layout(
        **plot_defaults("KS per cecha", 320),
        yaxis_title="KS statistic",
    )
    return fig
