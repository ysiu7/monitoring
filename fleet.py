"""Fleet View — karty modeli zgodne z input-time / outcome-time."""

from dash import html

from theme import C, FONT, TASK_COLOR, TASK_LABEL


def render_fleet_view(monitors: dict) -> html.Div:
    cards = [_model_card(name, mon) for name, mon in monitors.items()]

    return html.Div(
        [
            html.Div(
                style={"marginBottom": "24px"},
                children=[
                    html.H1(
                        "Model Fleet",
                        style={
                            "color": C["text"],
                            "fontSize": "22px",
                            "fontWeight": "700",
                            "fontFamily": FONT["sans"],
                            "margin": "0 0 6px",
                        },
                    ),
                    html.P(
                        f"{len(monitors)} modeli monitorowanych · kliknij kartę aby zobaczyć szczegóły",
                        style={
                            "color": C["text_faint"],
                            "fontSize": "13px",
                            "margin": "0",
                        },
                    ),
                ],
            ),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(auto-fill, minmax(380px, 1fr))",
                    "gap": "16px",
                },
                children=cards,
            ),
        ]
    )


def _model_card(name: str, mon) -> html.Div:
    cfg = mon.cfg
    task = mon.task
    sin = mon.summary_input
    sout = mon.summary_outcome
    color = TASK_COLOR.get(task, C["primary"])

    alerts = mon.summary.get("alerts", [])
    has_alerts = len(alerts) > 0
    has_drift = sin.get("has_drift", False)

    border_color = (
        C["accent"] if has_alerts else C["warn"] if has_drift else C["border"]
    )

    if task == "binary":
        kpis = [
            ("Score drift KS", _fmt_metric(sin.get("score_drift", {}).get("ks_stat"))),
            ("Pred positive", _fmt_metric(sin.get("pred_positive_rate_cur"))),
            ("ROC-AUC closed", _fmt_metric(sout.get("roc_auc"))),
        ]
    else:
        kpis = [
            ("Uplift score KS", _fmt_metric(sin.get("score_drift", {}).get("ks_stat"))),
            ("Share ≥ próg", _fmt_metric(sin.get("share_above_threshold_cur"))),
            ("Obs outcome", _fmt_metric(sout.get("observed_outcome_rate"))),
        ]

    kpi_els = [
        html.Div(
            style={"textAlign": "center"},
            children=[
                html.Div(
                    val,
                    style={
                        "fontFamily": FONT["mono"],
                        "fontSize": "18px",
                        "fontWeight": "700",
                        "color": color,
                    },
                ),
                html.Div(
                    lbl,
                    style={
                        "fontSize": "10px",
                        "color": C["text_faint"],
                        "textTransform": "uppercase",
                        "letterSpacing": "0.08em",
                        "marginTop": "2px",
                    },
                ),
            ],
        )
        for lbl, val in kpis
    ]

    alert_badge = []
    if has_alerts:
        alert_badge = [
            html.Span(
                f"⚠ {', '.join(alerts[:3])}",
                style={
                    "background": "rgba(248,113,113,0.12)",
                    "color": C["accent"],
                    "fontSize": "10px",
                    "padding": "2px 8px",
                    "borderRadius": "4px",
                    "fontFamily": FONT["mono"],
                },
            )
        ]

    return html.Div(
        id={"type": "model-card", "index": name},
        n_clicks=0,
        style={
            "background": C["surface"],
            "border": f"1px solid {border_color}",
            "borderRadius": "12px",
            "padding": "20px",
            "cursor": "pointer",
            "transition": "border-color 0.2s, box-shadow 0.2s",
        },
        children=[
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "flex-start",
                    "marginBottom": "16px",
                },
                children=[
                    html.Div(
                        [
                            html.Div(
                                name,
                                style={
                                    "fontWeight": "700",
                                    "fontSize": "15px",
                                    "color": C["text"],
                                    "marginBottom": "3px",
                                },
                            ),
                            html.Div(
                                cfg.get("description", ""),
                                style={
                                    "fontSize": "12px",
                                    "color": C["text_faint"],
                                    "maxWidth": "250px",
                                },
                            ),
                        ]
                    ),
                    html.Div(
                        style={
                            "display": "flex",
                            "flexDirection": "column",
                            "alignItems": "flex-end",
                            "gap": "4px",
                        },
                        children=[
                            html.Span(
                                TASK_LABEL.get(task, task),
                                style={
                                    "background": f"{color}20",
                                    "color": color,
                                    "fontSize": "10px",
                                    "padding": "2px 8px",
                                    "borderRadius": "4px",
                                    "fontFamily": FONT["mono"],
                                    "fontWeight": "600",
                                },
                            ),
                            *alert_badge,
                        ],
                    ),
                ],
            ),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "space-around",
                    "padding": "12px 0",
                    "borderTop": f"1px solid {C['border']}",
                    "borderBottom": f"1px solid {C['border']}",
                    "marginBottom": "14px",
                },
                children=kpi_els,
            ),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "marginTop": "12px",
                    "alignItems": "center",
                },
                children=[
                    html.Span(
                        f"Outcome coverage: {sout.get('outcome_coverage_cur', 0):.1%}",
                        style={"fontSize": "11px", "color": C["text_faint"]},
                    ),
                    html.Span(
                        f"Drift: {sin.get('n_drifted', 0)}/{sin.get('n_features', 0)}",
                        style={
                            "fontSize": "11px",
                            "color": C["text_faint"],
                            "fontFamily": FONT["mono"],
                        },
                    ),
                ],
            ),
            html.Div(
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "marginTop": "10px",
                    "alignItems": "center",
                },
                children=[
                    html.Span(
                        f"Właściciel: {cfg.get('owner', '—')}",
                        style={"fontSize": "11px", "color": C["text_faint"]},
                    ),
                    html.Span(
                        "Szczegóły →",
                        style={
                            "fontSize": "11px",
                            "color": color,
                            "fontWeight": "600",
                        },
                    ),
                ],
            ),
        ],
    )


def _fmt_metric(value, digits=3):
    try:
        if value is None or str(value) == "nan":
            return "—"
        return f"{float(value):.{digits}f}"
    except Exception:
        return "—"
