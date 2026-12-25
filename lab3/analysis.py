import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


SEED = 67
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]


def synthetic_samples():
    rng = np.random.default_rng(SEED)
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def iris_frame():
    iris = load_iris(as_frame=True)
    frame = iris.data.copy()
    frame.columns = FEATURES
    frame["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return frame


def describe(values):
    x = np.asarray(values.dropna(), dtype=float)
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75], method="linear")
    return {
        "n": len(x),
        "min": x.min(),
        "max": x.max(),
        "mean": x.mean(),
        "median": median,
        "sd": x.std(ddof=0),
        "sd_corrected": x.std(ddof=1),
        "q1": q1,
        "q3": q3,
        "range": np.ptp(x),
        "iqr": q3 - q1,
    }


def summary(samples, iris):
    rows = {name: describe(x) for name, x in samples.items()}
    for name in FEATURES:
        rows[name] = describe(iris[name])
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("sample")


def petals_by_species(iris):
    return {
        name: iris.loc[iris["species"] == name, "petal_length"]
        for name in SPECIES
    }


def petal_summary(groups):
    rows = {}
    for name, x in groups.items():
        row = describe(x)
        delta = 1.5 * row["iqr"]
        inside = x.between(row["q1"] - delta, row["q3"] + delta)
        row["lower_whisker"] = x[inside].min()
        row["upper_whisker"] = x[inside].max()
        row["outliers"] = (~inside).sum()
        row["lt_median"] = (x < row["median"]).mean()
        row["le_median"] = (x <= row["median"]).mean()
        row["lt_4"] = (x < 4).sum()
        row["eq_4"] = (x == 4).sum()
        row["le_4"] = (x <= 4).sum()
        row["share_le_4"] = (x <= 4).mean()
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("species")


def empirical_cdf(values):
    x, counts = np.unique(values, return_counts=True)
    return x, np.cumsum(counts) / len(values)


def cdf_table(groups):
    rows = []
    for name, values in groups.items():
        x, y = empirical_cdf(values)
        rows.append(pd.DataFrame({"sample": name, "x": x, "cdf": y}))
    return pd.concat(rows, ignore_index=True)


def strongest_pair(correlation):
    i, j = np.triu_indices(len(correlation), k=1)
    values = correlation.to_numpy()[i, j]
    best = np.argmax(np.abs(values))
    return correlation.index[i[best]], correlation.columns[j[best]], values[best]


def bootstrap(values, repeats=1000):
    rng = np.random.default_rng(SEED)
    samples = rng.choice(np.asarray(values), (repeats, len(values)), replace=True)
    results = pd.DataFrame({
        "mean": samples.mean(axis=1),
        "median": np.median(samples, axis=1),
    })
    results.index = pd.RangeIndex(1, repeats + 1, name="repeat")
    return results


def stability(values, results):
    original = pd.Series({"mean": np.mean(values), "median": np.median(values)})
    return pd.DataFrame({
        "original": original,
        "average": results.mean(),
        "sd": results.std(ddof=0),
        "sd_corrected": results.std(ddof=1),
        "mean_abs_change": (results - original).abs().mean(),
        "q025": results.quantile(0.025),
        "q975": results.quantile(0.975),
    }).rename_axis("statistic")
