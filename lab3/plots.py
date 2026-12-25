import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

from analysis import SPECIES, empirical_cdf


INK = "#000000"
BLUE = "#1f77b4"
COLORS = ["#e31c21", "#008000", "#1d27d0"]
MARKERS = ["o", "^", "s"]
GRID = "#dddddd"
MEAN = "#e31c21"
MEDIAN = "#008000"
LABELS = ["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"]

plt.rcParams.update({"font.size": 11, "axes.titlepad": 9})


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def histograms(samples, folder):
    lo, hi = samples.min().min(), samples.max().max()
    edges = np.linspace(lo, hi, 21)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 7.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Распределение значений при общих границах 20 интервалов")
    for ax, (name, x) in zip(axes, samples.items()):
        ax.hist(x, bins=edges, color=BLUE)
        ax.axvline(x.mean(), ymax=0.76, color=MEAN, lw=2, label=f"Среднее {x.mean():.4f}")
        ax.axvline(x.median(), ymax=0.76, color=MEDIAN, lw=2.2, ls="--", label=f"Медиана {x.median():.4f}")
        ax.set_title(f"Выборка {name}")
        ax.set_xlabel("Значение, усл. ед.")
        ax.legend(loc="upper center", fontsize=10, frameon=False)
        ax.set_xticks(range(-3, 4))
    axes[0].set_ylabel("Число наблюдений")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.36)
    save(fig, folder / "01_samples.png")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 7.55), sharex=True, layout="constrained")
    fig.suptitle("Выборка C при разном числе интервалов")
    for ax, n in zip(axes, [5, 15, 40]):
        ax.hist(samples["C"], bins=n, range=(lo, hi), color=BLUE)
        ax.set_title(f"{n} интервалов")
        ax.set_xlabel("Значение, усл. ед.")
        ax.set_xticks(range(-3, 4))
    axes[0].set_ylabel("Число наблюдений")
    save(fig, folder / "02_bins.png")


def species_counts(counts, folder):
    fig, ax = plt.subplots(figsize=(9, 3.1), layout="constrained")
    bars = ax.bar(SPECIES, counts, width=0.56, color=BLUE)
    ax.bar_label(bars, labels=[f"{n} ({n / counts.sum():.2%})" for n in counts], padding=4)
    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_title("Состав выборки Iris по видам")
    ax.set_xlabel("Вид ириса")
    ax.set_ylabel("Число растений")
    save(fig, folder / "03_species.png")


def boxes(groups, folder):
    fig, ax = plt.subplots(figsize=(9, 3.85), layout="constrained")
    boxes = ax.boxplot(list(groups.values()), tick_labels=list(groups), whis=1.5,
                       widths=0.46, patch_artist=True, medianprops={"color": "red", "linewidth": 2},
                       flierprops={"marker": "o", "markersize": 5, "markeredgecolor": INK})
    for i, (box, x) in enumerate(zip(boxes["boxes"], groups.values()), 1):
        box.set(facecolor="white", edgecolor="black")
        ax.text(i + 0.27, x.median(), f"{x.median():.2f}", va="center", color="red")
    ax.set_title("Длина лепестка у трёх видов ирисов")
    ax.set_ylabel("Длина лепестка, см")
    ax.set_xlabel("Вид ириса")
    ax.yaxis.set_major_locator(MultipleLocator(1))
    save(fig, folder / "04_boxes.png")


def scatter(iris, folder):
    fig, ax = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    for name, color, marker in zip(SPECIES, COLORS, MARKERS):
        part = iris[iris["species"] == name]
        ax.scatter(part["petal_length"], part["petal_width"], label=name,
                   marker=marker, color=color, alpha=0.72, s=50, edgecolor="white", linewidth=0.5)
    ax.legend(loc="upper left")
    ax.set_title("Связь длины и ширины лепестка")
    ax.set_xlabel("Длина лепестка, см")
    ax.set_ylabel("Ширина лепестка, см")
    ax.annotate("versicolor и virginica", xy=(4.8, 1.8), xytext=(2.70, 2.20),
                arrowprops={"arrowstyle": "->", "color": INK}, fontsize=10)
    save(fig, folder / "05_petals.png")


def heatmap(corr, folder):
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(4), [s.replace(" ", "\n") for s in LABELS])
    ax.set_yticks(range(4), LABELS)
    for (i, j), r in np.ndenumerate(corr.to_numpy()):
        ax.text(j, i, f"{r:.2f}", va="center", ha="center", fontsize=13, weight="bold",
                color="white" if abs(r) > 0.65 else INK)
    ax.set_title("Корреляции Пирсона для четырёх измерений Iris")
    fig.colorbar(im, ax=ax, label="Коэффициент r", ticks=[-1, -0.5, 0, 0.5, 1])
    save(fig, folder / "06_correlation.png")


def cdf_plot(groups, path, iris=False):
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    left = min(x.min() for x in groups.values()) - 0.25
    right = max(x.max() for x in groups.values()) + 0.25
    ax.axhline(0.5, color=INK, linestyle="--", linewidth=1.2)
    for (name, values), color, marker in zip(groups.items(), COLORS, MARKERS):
        x, y = empirical_cdf(values)
        median = np.median(values)
        ax.step(np.r_[left, x, right], np.r_[0, y, 1], where="post", color=color,
                lw=2.1, label=f"{name}   ·   Me = {median:.{2 if iris else 4}f}")
        ax.vlines(median, 0, 0.5, colors=color, linestyles=":", linewidth=1.4)
        ax.scatter(median, 0.5, marker=marker, facecolor="white", s=48 if iris else 30,
                   linewidth=1.6, edgecolor=color, zorder=4)
    if iris:
        ax.axvline(4, color=INK, linestyle="--", linewidth=1.3)
        for y, color in zip([np.mean(x <= 4) for x in groups.values()], COLORS):
            ax.scatter(4, y, color=color, zorder=4, s=48, edgecolor="white")
            ax.annotate(f"{y:.0%}", (4, y), (-12, 6), ha="right", textcoords="offset points",
                        color=color)
        ax.set_title("Эмпирическое распределение длины лепестка по видам")
        ax.set_xlabel("Длина лепестка, см")
    else:
        ax.set_title("Эмпирические функции распределения выборок A, B и C")
        ax.set_xlabel("Значение, усл. ед.")
    ax.set_ylabel("Накопленная доля наблюдений")
    ax.set_xlim(left, right)
    ax.set_ylim(-0.035, 1.085 if iris else 1.035)
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.legend(loc="lower right" if iris else "upper left", fontsize=10,
              frameon=True, facecolor="white", edgecolor="white", framealpha=0.96)
    save(fig, path)


def bootstrap_histograms(results, original, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharex=True, layout="constrained")
    fig.suptitle("Бутстреп длины лепестка setosa · 1000 повторений")
    left = np.floor(results.min().min() * 100) / 100 - 0.015
    right = np.ceil(results.max().max() * 100) / 100 + 0.025
    edges = np.arange(left, right, 0.01)
    for ax, name, title in zip(axes, ["mean", "median"], ["Среднее", "Медиана"]):
        ax.hist(results[name], bins=edges, color=BLUE)
        value = original[name]
        ax.axvline(value, ymax=0.85, color="red", ls="--", lw=2, label=f"Исходное значение {value:.3f}")
        ax.set_xlabel(f"{title}, см")
        ax.set_ylabel("Число повторений")
        ax.set_title(title)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
        ax.set_xticks([1.38, 1.42, 1.46, 1.50, 1.54])
        ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.legend(loc="upper left", fontsize=10)
    save(fig, folder / "09_bootstrap.png")
