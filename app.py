"""
╔══════════════════════════════════════════════════════════════════╗
║   ML Fleet Monitor  ·  Multi-Model Monitoring Dashboard         ║
║   Evidently AI + Plotly Dash                                    ║
╚══════════════════════════════════════════════════════════════════╝

Uruchomienie:
    pip install dash plotly evidently pandas numpy scikit-learn scipy pyarrow
    python app.py
    → http://127.0.0.1:8050
"""

import warnings

warnings.filterwarnings("ignore")

import dash
from dash import dcc, html, Input, Output, State, ctx

from config import MODEL_REGISTRY
from monitor import ModelMonitor
from fleet import render_fleet_view
from detail import render_detail_view, register_monitors as reg_detail
from uplift import render_uplift_view, register_monitors as reg_uplift
from theme import C, FONT


# ── Inicjalizacja monitorów ────────────────────────────────────────

monitors: dict[str, ModelMonitor] = {}

for name, cfg in MODEL_REGISTRY.items():
    try:
        monitors[name] = ModelMonitor(name, cfg)
        print(f"  ✓ {name} ({cfg['task']})")
    except Exception as e:
        print(f"  ✗ {name}: {e}")

# Rejestracja monitorów w komponentach (potrzebne do callbacków MATCH)
reg_detail(monitors)
reg_uplift(monitors)


# ── App ────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    title="ML Fleet Monitor",
    external_stylesheets=[
        (
            "https://fonts.googleapis.com/css2?"
            "family=Space+Grotesk:wght@400;500;600;700&"
            "family=JetBrains+Mono:wght@400;600&display=swap"
        )
    ],
    suppress_callback_exceptions=True,
)

app.layout = html.Div(
    style={
        "background": C["bg"],
        "minHeight": "100vh",
        "fontFamily": FONT["sans"],
    },
    children=[
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="selected-model", data=None),
        # ── TOPBAR ────────────────────────────────────────────────
        html.Div(
            style={
                "background": C["surface"],
                "borderBottom": f"1px solid {C['border']}",
                "padding": "0 32px",
                "height": "56px",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "space-between",
                "position": "sticky",
                "top": "0",
                "zIndex": "100",
            },
            children=[
                html.Div(
                    style={"display": "flex", "alignItems": "center", "gap": "24px"},
                    children=[
                        html.Div(
                            style={
                                "display": "flex",
                                "alignItems": "center",
                                "gap": "10px",
                            },
                            children=[
                                html.Div(
                                    "⬡",
                                    style={"color": C["primary"], "fontSize": "22px"},
                                ),
                                html.Span(
                                    "ML Fleet Monitor",
                                    style={
                                        "fontFamily": FONT["mono"],
                                        "fontWeight": "600",
                                        "fontSize": "16px",
                                        "color": C["text"],
                                    },
                                ),
                            ],
                        ),
                        html.Div(
                            id="breadcrumb",
                            style={
                                "color": C["muted"],
                                "fontSize": "13px",
                                "fontFamily": FONT["mono"],
                            },
                        ),
                    ],
                ),
                html.Div(
                    style={"display": "flex", "alignItems": "center", "gap": "16px"},
                    children=[
                        html.Div(
                            id="fleet-status-badge",
                            style={"fontSize": "12px", "fontFamily": FONT["mono"]},
                        ),
                        html.Button(
                            "← Fleet View",
                            id="btn-fleet",
                            n_clicks=0,
                            style={
                                "background": "transparent",
                                "border": f"1px solid {C['border']}",
                                "color": C["text_dim"],
                                "borderRadius": "6px",
                                "padding": "6px 14px",
                                "fontSize": "12px",
                                "cursor": "pointer",
                                "fontFamily": FONT["mono"],
                                "display": "none",
                            },
                        ),
                    ],
                ),
            ],
        ),
        # ── MAIN CONTENT ──────────────────────────────────────────
        html.Div(
            id="page-content",
            style={
                "padding": "28px 32px",
                "maxWidth": "1440px",
                "margin": "0 auto",
            },
        ),
    ],
)


# ── HELPERS ────────────────────────────────────────────────────────


def _fleet_button_style(show: bool):
    base = {
        "background": "transparent",
        "border": f"1px solid {C['border']}",
        "color": C["text_dim"],
        "borderRadius": "6px",
        "padding": "6px 14px",
        "fontSize": "12px",
        "cursor": "pointer",
        "fontFamily": FONT["mono"],
    }
    return {**base, "display": "inline-block" if show else "none"}


def _fleet_status_badge():
    n_drift = sum(1 for m in monitors.values() if m.summary_input.get("has_drift"))
    n_total = len(monitors)

    n_outcome_alerts = sum(
        1 for m in monitors.values() if len(m.summary_outcome.get("alerts", [])) > 0
    )

    if n_outcome_alerts > 0:
        badge_color = C["accent"]
        prefix = "⚠"
    elif n_drift > 0:
        badge_color = C["warn"]
        prefix = "●"
    else:
        badge_color = C["secondary"]
        prefix = "●"

    return html.Span(
        f"{prefix}  drift: {n_drift}/{n_total} · outcome alerts: {n_outcome_alerts}",
        style={
            "color": badge_color,
            "fontSize": "12px",
            "fontFamily": FONT["mono"],
        },
    )


def _render_model_page(model_name: str):
    mon = monitors[model_name]
    if mon.cfg["task"] == "uplift":
        return render_uplift_view(model_name, mon)
    return render_detail_view(model_name, mon)


# ── CALLBACKS ──────────────────────────────────────────────────────


@app.callback(
    Output("page-content", "children"),
    Output("selected-model", "data"),
    Output("breadcrumb", "children"),
    Output("btn-fleet", "style"),
    Output("fleet-status-badge", "children"),
    Input("url", "pathname"),
    Input("btn-fleet", "n_clicks"),
    Input({"type": "model-card", "index": dash.ALL}, "n_clicks"),
    State("selected-model", "data"),
)
def route(pathname, btn_fleet, card_clicks, current_model):
    triggered = ctx.triggered_id
    badge = _fleet_status_badge()

    # Kliknięcie karty modelu
    if isinstance(triggered, dict) and triggered.get("type") == "model-card":
        model_name = triggered["index"]
        if model_name in monitors:
            return (
                _render_model_page(model_name),
                model_name,
                f"/ {model_name}",
                _fleet_button_style(True),
                badge,
            )

    # Obsługa prostego routingu po URL, jeśli kiedyś zechcesz wejść bezpośrednio
    if pathname and pathname.startswith("/model/"):
        model_name = pathname.replace("/model/", "", 1)
        if model_name in monitors:
            return (
                _render_model_page(model_name),
                model_name,
                f"/ {model_name}",
                _fleet_button_style(True),
                badge,
            )

    # Powrót do fleet lub stan domyślny
    return (
        render_fleet_view(monitors),
        None,
        "",
        _fleet_button_style(False),
        badge,
    )


if __name__ == "__main__":
    print("\n" + "═" * 56)
    print("  ML Fleet Monitor  ·  http://127.0.0.1:8050")
    print("═" * 56)
    app.run(debug=False, port=8050)
