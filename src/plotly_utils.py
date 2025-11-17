# src/plotly_utils.py
import plotly.io as pio
from plotly.graph_objs import Figure

def fig_to_html_div(fig: Figure, include_plotlyjs: str = "cdn") -> str:
    """
    Convert a Plotly Figure to a standalone HTML div (string).
    include_plotlyjs: 'cdn' | 'inline' | False
    """
    # pio.to_html returns a full html page by default; we ask for full_html=False to get only the div+script
    return pio.to_html(fig, include_plotlyjs=include_plotlyjs, full_html=False)
