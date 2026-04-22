"""Centralna paleta kolorów i fonty dla całego dashboardu."""

C = {
    "bg": "#07090F",
    "surface": "#0F1117",
    "surface2": "#161B27",
    "border": "#1E2433",
    "border2": "#2A3245",
    "primary": "#4F8EF7",
    "primary_dim": "#1E3A6E",
    "secondary": "#34D399",
    "accent": "#F87171",
    "warn": "#FBBF24",
    "purple": "#A78BFA",
    "muted": "#4B5568",
    "text": "#E2E8F0",
    "text_dim": "#94A3B8",
    "text_faint": "#475569",
}

FONT = {
    "sans": "'Space Grotesk', sans-serif",
    "mono": "'JetBrains Mono', monospace",
}

TASK_COLOR = {
    "binary": C["primary"],
    "uplift": C["purple"],
}

TASK_LABEL = {
    "binary": "Binary Classification",
    "uplift": "Uplift Modelling",
}


def plot_defaults(title="", height=320):
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=C["bg"],
        font=dict(color=C["text_dim"], family=FONT["mono"], size=11),
        margin=dict(l=48, r=20, t=44 if title else 20, b=40),
        height=height,
        title=dict(text=title, font=dict(color=C["text"], size=13), x=0, xref="paper")
        if title
        else None,
        xaxis=dict(
            gridcolor=C["border"], linecolor=C["border"], zerolinecolor=C["border"]
        ),
        yaxis=dict(
            gridcolor=C["border"], linecolor=C["border"], zerolinecolor=C["border"]
        ),
    )
