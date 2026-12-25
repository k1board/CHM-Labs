import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis import SPECIES
from plots import COLORS, GRID, INK, LABELS, ORANGE


def save_html(fig, path, title):
    fig.update_layout(
        template="plotly_white", title=dict(text=title, x=0.5, xanchor="center"),
        font=dict(family="Arial, sans-serif", size=15, color=INK),
        height=560, margin=dict(t=95, b=95, l=80, r=50),
        hoverlabel=dict(font_size=15),
    )
    html = fig.to_html(
        include_plotlyjs=True, full_html=True, div_id=path.stem,
        config={"displaylogo": False, "responsive": True},
    )
    html = html.replace("<head>", f'<head><title>{title}</title>')
    path.write_text(html, encoding="utf-8", newline="\n")


def compare_bins(c, folder):
    bins = [5, 15, 40]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"{k} интервалов" for k in bins],
                        horizontal_spacing=0.065)
    for i, k in enumerate(bins, 1):
        counts, edges = np.histogram(c, bins=k, range=(c.min(), c.max()))
        intervals = [
            f"[{a:.3f}, {b:.3f}{']' if j == k - 1 else ')'}"
            for j, (a, b) in enumerate(zip(edges, edges[1:]))
        ]
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges),
            marker=dict(color=ORANGE, line=dict(color="white", width=1)),
            customdata=intervals,
            hovertemplate="Интервал %{customdata}<br>Наблюдений %{y}<extra></extra>",
        ), row=1, col=i)
        fig.update_xaxes(title="Значение, усл. ед.", range=[c.min(), c.max()], row=1, col=i)
    fig.update_yaxes(title="Число наблюдений", row=1, col=1)
    fig.update_yaxes(gridcolor=GRID, rangemode="tozero")
    fig.update_layout(showlegend=False, bargap=0)
    save_html(fig, folder / "02_bins.html", "Распределение C при разном числе интервалов")


def scatter(iris, folder):
    fig = go.Figure()
    for name, color, symbol in zip(SPECIES, COLORS, ["circle", "triangle-up", "square"]):
        part = iris.loc[iris["species"] == name]
        points = part.groupby(["petal_length", "petal_width"]).size().reset_index(name="count")
        fig.add_trace(go.Scatter(
            name=name, x=points["petal_length"], y=points["petal_width"], mode="markers",
            marker=dict(symbol=symbol, size=11, color=color, opacity=0.78, line_width=0.5,
                        line_color="white"),
            customdata=points["count"],
            hovertemplate="<b>" + name + "</b><br>Длина %{x:.1f} см<br>Ширина %{y:.1f} см"
                          "<br>Растений в точке %{customdata}<extra></extra>",
        ))
    fig.update_xaxes(title="Длина лепестка, см", gridcolor=GRID)
    fig.update_yaxes(title="Ширина лепестка, см", gridcolor=GRID)
    fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.16))
    save_html(fig, folder / "05_petals.html", "Длина и ширина лепестка у трёх видов ирисов")


def heatmap(correlation, folder):
    x = [name.replace(" ", "<br>") for name in LABELS]
    fig = go.Figure(go.Heatmap(
        x=x, y=LABELS, z=correlation.to_numpy(), zmin=-1, zmax=1, colorscale="RdBu",
        texttemplate="%{z:.2f}", textfont_size=19, colorbar=dict(title="r", dtick=0.5),
        hovertemplate="%{y}<br>%{x}<br>r = %{z:.5f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(automargin=True)
    save_html(fig, folder / "06_correlation.html", "Корреляции Пирсона для четырёх измерений Iris")
