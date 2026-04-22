"""Detail View dla modeli binary z podziałem input-time / outcome-time."""

import dash
from dash import html, dcc, Input, Output, callback, MATCH
import plotly.graph_objects as go

from theme import C, FONT, plot_defaults
from ui import kpi_card, section_header, graph_card, drift_table, fig_feature_dist

monitors = {}


def register_monitors(_monitors: dict):
    global monitors
    monitors = _monitors


def render_detail_view(model_name: str, mon) -> html.Div:
    sin = mon.summary_input
    sout = mon.summary_outcome
    ref = mon.ref_metrics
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
            section_header("1. Znane w momencie scoringu"),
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
                        "KS drift score",
                        sin.get("score_drift", {}).get("ks_stat"),
                        alert=sin.get("score_drift", {}).get("drift", False),
                    ),
                    kpi_card(
                        "Pred positive",
                        sin.get("pred_positive_rate_cur"),
                        ref_value=sin.get("pred_positive_rate_ref"),
                    ),
                    kpi_card(
                        "Share >= threshold",
                        sin.get("share_above_threshold_cur"),
                        ref_value=sin.get("share_above_threshold_ref"),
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
                        "Accuracy",
                        sout.get("accuracy"),
                        ref_value=ref.get("accuracy"),
                        alert="accuracy" in sout.get("alerts", []),
                    ),
                    kpi_card(
                        "F1-Score",
                        sout.get("f1"),
                        ref_value=ref.get("f1"),
                        alert="f1" in sout.get("alerts", []),
                    ),
                    kpi_card(
                        "Precision",
                        sout.get("precision"),
                        ref_value=ref.get("precision"),
                    ),
                    kpi_card(
                        "Recall",
                        sout.get("recall"),
                        ref_value=ref.get("recall"),
                    ),
                    kpi_card(
                        "ROC-AUC",
                        sout.get("roc_auc"),
                        ref_value=ref.get("roc_auc"),
                        alert="roc_auc" in sout.get("alerts", []),
                    ),
                    kpi_card(
                        "Outcome coverage",
                        sout.get("outcome_coverage_cur"),
                        ref_value=sout.get("outcome_coverage_ref"),
                    ),
                    kpi_card(
                        "Target rate",
                        sout.get("target_rate_cur"),
                        ref_value=sout.get("target_rate_ref"),
                    ),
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
                    graph_card(fig_confusion(mon)),
                    graph_card(fig_score_dist(mon)),
                ],
            ),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "16px",
                    "marginTop": "16px",
                },
                children=[
                    graph_card(fig_roc(mon)),
                    graph_card(fig_pr(mon)),
                ],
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
                        id={"type": "feature-dropdown", "model": model_name},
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
                        id={"type": "feature-dist-out", "model": model_name},
                        style={"marginTop": "12px"},
                    ),
                ],
            ),
            section_header("Tabela driftu", color=C["warn"]),
            drift_table(mon.drift_stats),
        ]
    )


@callback(
    Output({"type": "feature-dist-out", "model": MATCH}, "children"),
    Input({"type": "feature-dropdown", "model": MATCH}, "value"),
    prevent_initial_call=False,
)
def update_feature_dist_binary(feature):
    from dash import ctx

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


def fig_confusion(mon):
    fig = go.Figure(
        go.Heatmap(
            z=mon.cm,
            x=["Pred 0", "Pred 1"],
            y=["True 0", "True 1"],
            colorscale=[[0, C["bg"]], [0.5, "#1A3A6E"], [1, C["primary"]]],
            showscale=False,
            text=mon.cm.astype(str),
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=18),
        )
    )
    fig.update_layout(
        **plot_defaults("Macierz pomyłek · outcome observed", 300),
        xaxis_title="Predykcja",
        yaxis_title="Rzeczywistość",
    )
    return fig


def fig_score_dist(mon):
    fig = go.Figure()
    for scores, color, label in [
        (mon.score_0, C["secondary"], "Klasa 0"),
        (mon.score_1, C["accent"], "Klasa 1"),
    ]:
        fig.add_trace(
            go.Histogram(
                x=scores,
                name=label,
                opacity=0.72,
                marker_color=color,
                nbinsx=35,
                histnorm="probability density",
            )
        )
    fig.update_layout(
        **plot_defaults("Rozkład score · observed outcomes", 300),
        barmode="overlay",
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.25),
    )
    return fig


def fig_roc(mon):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=mon.fpr,
            y=mon.tpr,
            fill="tozeroy",
            fillcolor="rgba(79,142,247,0.13)",
            line=dict(color=C["primary"], width=2),
            name=f"AUC {mon.roc_auc_val:.3f}",
        )
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color=C["muted"], dash="dot"),
    )
    fig.update_layout(
        **plot_defaults("ROC · observed outcomes", 300),
        xaxis_title="FPR",
        yaxis_title="TPR",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def fig_pr(mon):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=mon.rec_curve,
            y=mon.prec_curve,
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.13)",
            line=dict(color=C["secondary"], width=2),
            name="Precision-Recall",
        )
    )
    fig.update_layout(
        **plot_defaults("PR Curve · observed outcomes", 300),
        xaxis_title="Recall",
        yaxis_title="Precision",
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
