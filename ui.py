"""Wspólne elementy UI używane przez wszystkie widoki."""

from dash import html, dcc
import math
import plotly.graph_objects as go
from theme import C, FONT, plot_defaults


def _is_missing(value):
    try:
        return value is None or (isinstance(value, float) and math.isnan(value))
    except Exception:
        return value is None


def _fmt_delta(value, ref_value):
    try:
        if _is_missing(value) or _is_missing(ref_value):
            return None
        delta = float(value) - float(ref_value)
        sign = "▲" if delta >= 0 else "▼"
        col = C["secondary"] if delta >= 0 else C["accent"]
        return html.Div(
            f"{sign} {abs(delta):.3f} vs ref",
            style={
                "color": col,
                "fontSize": "11px",
                "fontFamily": FONT["mono"],
                "marginTop": "4px",
            },
        )
    except Exception:
        return None


def kpi_card(
    title, value, ref_value=None, fmt="{:.3f}", unit="", alert=False, width="auto"
):
    try:
        val_str = "—" if _is_missing(value) else fmt.format(value) + unit
    except Exception:
        val_str = str(value) + unit if not _is_missing(value) else "—"

    delta_el = _fmt_delta(value, ref_value)
    border = C["accent"] if alert else C["border"]
    bg = "rgba(248,113,113,0.05)" if alert else C["surface2"]
    value_color = C["accent"] if alert else C["primary"]

    return html.Div(
        style={
            "background": bg,
            "border": f"1px solid {border}",
            "borderRadius": "10px",
            "padding": "16px 20px",
            "flex": "1",
            "minWidth": "130px",
            "width": width,
        },
        children=[
            html.Div(
                title,
                style={
                    "color": C["text_faint"],
                    "fontSize": "10px",
                    "fontWeight": "600",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.1em",
                    "fontFamily": FONT["mono"],
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                val_str,
                style={
                    "color": value_color,
                    "fontSize": "24px",
                    "fontWeight": "700",
                    "fontFamily": FONT["mono"],
                    "lineHeight": "1",
                },
            ),
            *([delta_el] if delta_el else []),
        ],
    )


def section_header(title, color=None):
    color = color or C["primary"]
    return html.Div(
        title,
        style={
            "color": C["text_dim"],
            "fontSize": "10px",
            "fontWeight": "600",
            "letterSpacing": "0.14em",
            "textTransform": "uppercase",
            "fontFamily": FONT["mono"],
            "borderLeft": f"3px solid {color}",
            "paddingLeft": "10px",
            "margin": "28px 0 14px",
        },
    )


def card(children, style=None):
    base = {
        "background": C["surface"],
        "border": f"1px solid {C['border']}",
        "borderRadius": "10px",
        "overflow": "hidden",
    }
    if style:
        base.update(style)
    return html.Div(style=base, children=children)


def graph_card(fig, style=None):
    return card(dcc.Graph(figure=fig, config={"displayModeBar": False}), style=style)


def drift_table(drift_stats: dict):
    rows = []
    for i, (feat, info) in enumerate(drift_stats.items()):
        is_drift = info["drift"]
        row_bg = C["surface"] if i % 2 == 0 else C["surface2"]
        rows.append(
            html.Tr(
                style={"background": row_bg},
                children=[
                    html.Td(feat, style=_td(mono=True)),
                    html.Td(f"{info['ks_stat']:.4f}", style=_td(mono=True)),
                    html.Td(
                        f"{info['p_value']:.4f}",
                        style=_td(
                            mono=True, color=C["accent"] if is_drift else C["text"]
                        ),
                    ),
                    html.Td(
                        html.Span(
                            "⚠ DRIFT" if is_drift else "✓ OK",
                            style={
                                "color": C["accent"] if is_drift else C["secondary"],
                                "fontFamily": FONT["mono"],
                                "fontSize": "11px",
                                "fontWeight": "600",
                            },
                        ),
                        style=_td(),
                    ),
                ],
            )
        )

    return card(
        html.Table(
            style={"width": "100%", "borderCollapse": "collapse"},
            children=[
                html.Thead(
                    html.Tr(
                        [
                            html.Th(
                                h,
                                style={
                                    "padding": "10px 16px",
                                    "textAlign": "left",
                                    "color": C["text_faint"],
                                    "fontSize": "10px",
                                    "textTransform": "uppercase",
                                    "letterSpacing": "0.1em",
                                    "fontFamily": FONT["mono"],
                                    "borderBottom": f"1px solid {C['border']}",
                                },
                            )
                            for h in ["Cecha", "KS Statistic", "p-value", "Status"]
                        ]
                    )
                ),
                html.Tbody(rows),
            ],
        )
    )


def _td(mono=False, color=None):
    return {
        "padding": "9px 16px",
        "fontFamily": FONT["mono"] if mono else FONT["sans"],
        "fontSize": "13px",
        "color": color or C["text"],
    }


def fig_feature_dist(ref_df, cur_df, feature, drift_info):
    fig = go.Figure()
    for df, color, label in [
        (ref_df, C["primary"], "Referencja"),
        (cur_df, C["accent"], "Bieżące dane"),
    ]:
        fig.add_trace(
            go.Histogram(
                x=df[feature],
                name=label,
                opacity=0.7,
                marker_color=color,
                nbinsx=40,
                histnorm="probability density",
            )
        )
    suffix = " ⚠ DRIFT" if drift_info.get("drift", False) else " ✓ OK"
    fig.update_layout(
        **plot_defaults(f"{feature}{suffix}", height=280),
        barmode="overlay",
        legend=dict(
            bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.25, font=dict(size=11)
        ),
    )
    return fig
