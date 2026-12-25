from pathlib import Path

import pandas as pd

import interactive
import plots
from analysis import (
    FEATURES, SPECIES, bootstrap, cdf_table, iris_frame, petal_summary,
    petals_by_species, stability, strongest_pair, summary, synthetic_samples,
)


ROOT = Path(__file__).resolve().parent


def save_table(table, path, index=True):
    table.to_csv(path, index=index, encoding="utf-8-sig", lineterminator="\n")


def run(folder=ROOT):
    data = folder / "data"
    results = folder / "results"
    figures = folder / "plots"
    for path in [data, results, figures]:
        path.mkdir(parents=True, exist_ok=True)

    samples, iris = synthetic_samples(), iris_frame()
    save_table(samples, data / "samples.csv", index=False)
    save_table(iris, data / "iris.csv", index=False)
    counts = iris["species"].value_counts().reindex(SPECIES)
    composition = pd.DataFrame({"count": counts, "share": counts / len(iris)})
    schema = pd.DataFrame({"dtype": iris.dtypes.astype(str), "missing": iris.isna().sum()})
    save_table(schema.rename_axis("column"), results / "schema.csv")
    save_table(composition.rename_axis("species"), results / "species.csv")
    print("Первые пять растений Iris")
    print(iris.head().to_string(index=False))
    print("Размер таблицы", iris.shape)
    print(schema)
    print(composition)

    stats = summary(samples, iris)
    groups = petals_by_species(iris)
    petals = petal_summary(groups)
    ordered = samples["A"].sort_values(ignore_index=True)
    save_table(stats, results / "summary.csv")
    save_table(petals, results / "petals.csv")
    save_table(ordered.to_frame(), results / "sorted_A.csv", index=False)
    print("\nЧисловые характеристики")
    print(stats.round(6).to_string())
    print("\nДлина лепестка по видам, см")
    print(petals.round(6).to_string())
    print("Первые пять значений A", ordered.head().to_numpy())
    print("Последние пять значений A", ordered.tail().to_numpy())
    print("Наибольшее стандартное отклонение", stats.loc[samples.columns, "sd"].idxmax())
    print("Наибольший IQR у Iris", stats.loc[FEATURES, "iqr"].idxmax())

    corr = iris[FEATURES].corr(method="pearson")
    save_table(corr.rename_axis("feature"), results / "correlations.csv")
    first, second, r = strongest_pair(corr)
    print("\nКорреляции Пирсона")
    print(corr.round(6))
    print(f"Сильнейшая связь по модулю у {first} и {second}, r = {r:.6f}")

    sample_groups = dict(samples.items())
    save_table(cdf_table(sample_groups), results / "cdf_samples.csv", index=False)
    save_table(cdf_table(groups), results / "cdf_iris.csv", index=False)
    central = (samples.abs() <= 0.5).sum()
    save_table(central.to_frame("count_abs_le_0.5").rename_axis("sample"), results / "central.csv")
    print("Число значений на отрезке [-0.5, 0.5]")
    print(central)
    print("Доля растений с длиной лепестка не более 4 см")
    print(petals[["lt_4", "eq_4", "le_4", "share_le_4"]])

    values = groups["setosa"]
    repeats = bootstrap(values)
    comparison = stability(values, repeats)
    save_table(repeats, results / "bootstrap.csv")
    save_table(comparison, results / "stability.csv")
    print("\nБутстреп для setosa")
    print(comparison.round(6).to_string())
    print("Частоты медиан")
    print(repeats["median"].value_counts().sort_index())

    plots.histograms(samples, figures)
    plots.species_counts(counts, figures)
    plots.boxes(groups, figures)
    plots.scatter(iris, figures)
    plots.heatmap(corr, figures)
    plots.cdf_plot(sample_groups, figures / "07_cdf_samples.png")
    plots.cdf_plot(groups, figures / "08_cdf_iris.png", iris=True)
    plots.bootstrap_histograms(repeats, comparison["original"], figures)
    interactive.compare_bins(samples["C"], figures)
    interactive.scatter(iris, figures)
    interactive.heatmap(corr, figures)


if __name__ == "__main__":
    run()
