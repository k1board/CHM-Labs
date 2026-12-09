import argparse
import csv
from decimal import Decimal, localcontext
import html
import json
import math
from pathlib import Path
import platform
import sys
import time

from methods import METHODS


ROOT = Path(__file__).resolve().parent
C = 0.37
R = 0.4
FUNCTIONS = {
    "f1": (lambda x: x, -2.0, -2.0, -2.0),
    "f2": (lambda x: -x, -2.0, 2.0, 2.0),
    "f3": (lambda x: (x - C) ** 2, 0.0, C, C),
    "f4": (lambda x: abs(x - C), 0.0, C, C),
    "f5": (lambda x: (x - C) ** 4, 0.0, C, C),
    "f6": (lambda x: max(abs(x - C) - R, 0.0) ** 2, 0.0, C - R, C + R),
    "f0": (lambda x: 1.0, 1.0, -2.0, 2.0),
    "boundary": (lambda x: (x - 2) ** 2, 0.0, 2.0, 2.0),
    "g": (lambda x: min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15), 0.0, 1.2, 1.2),
}
COLORS = ["#1965b0", "#dc6b19", "#23934d", "#a13293", "#cf3a41", "#777777"]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_plot(path, series, title, xlabel, ylabel, logx=False, logy=False):
    width, height = 920, 550
    left, top, right, bottom = 92, 58, 695, 465
    transform_x = (lambda x: math.log10(x)) if logx else (lambda x: x)
    transform_y = (lambda y: math.log10(y)) if logy else (lambda y: y)
    converted = []
    for name, xs, ys in series:
        points = [(transform_x(x), transform_y(y)) for x, y in zip(xs, ys)
                  if math.isfinite(x) and math.isfinite(y)
                  and (x > 0 or not logx) and (y > 0 or not logy)]
        converted.append((name, points))
    all_points = [p for _, points in converted for p in points]
    if not all_points:
        return
    xmin, xmax = min(p[0] for p in all_points), max(p[0] for p in all_points)
    ymin, ymax = min(p[1] for p in all_points), max(p[1] for p in all_points)
    if xmin == xmax:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    pad = (ymax - ymin) * 0.04
    ymin, ymax = ymin - pad, ymax + pad
    px = lambda x: left + (x - xmin) / (xmax - xmin) * (right - left)
    py = lambda y: bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#222" font-size="13">',
             f'<text x="{left}" y="29" font-size="19">{html.escape(title)}</text>']
    for i in range(6):
        x = xmin + i / 5 * (xmax - xmin)
        y = ymin + i / 5 * (ymax - ymin)
        xl = f"{10**x:.2g}" if logx else f"{x:.4g}"
        yl = f"{10**y:.2g}" if logy else f"{y:.4g}"
        parts.extend([f'<path d="M {px(x):.2f} {top} V {bottom}" stroke="#e5e7eb"/>',
                      f'<path d="M {left} {py(y):.2f} H {right}" stroke="#e5e7eb"/>',
                      f'<text x="{px(x):.2f}" y="{bottom + 23}" text-anchor="middle">{xl}</text>',
                      f'<text x="{left - 9}" y="{py(y) + 4:.2f}" text-anchor="end">{yl}</text>'])
    parts.extend([f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#333"/>',
                  f'<text x="{(left + right) / 2}" y="{height - 29}" text-anchor="middle">{html.escape(xlabel)}</text>',
                  f'<text x="22" y="{(top + bottom) / 2}" transform="rotate(-90 22 {(top + bottom) / 2})" text-anchor="middle">{html.escape(ylabel)}</text>'])
    for i, (name, points) in enumerate(converted):
        color = COLORS[i % len(COLORS)]
        coords = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        if len(points) < 100:
            parts.extend(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="2.5" fill="{color}"/>' for x, y in points)
        parts.extend([f'<path d="M 720 {top + 22 * i} h 24" stroke="{color}" stroke-width="3"/>',
                      f'<text x="752" y="{top + 22 * i + 4}">{html.escape(name)}</text>'])
    parts.append('</g></svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def run_case(rows, histories, group, name, method, epsilon=None, budget=None, a=-2.0, b=2.0,
             function=None, suffix="", original=None):
    reference, minimum, low, high = FUNCTIONS[name]
    function = function or reference
    label = f"{group}_{name}_{method}_{suffix or (str(epsilon) if epsilon else str(budget))}"
    started = time.perf_counter()
    try:
        result = METHODS[method](function, a, b, epsilon=epsilon, budget=budget)
    except OverflowError as error:
        row = {"run": label, "group": group, "function": name, "method": method,
               "epsilon": epsilon, "budget": budget, "reason": "limit_exceeded",
               "theoretical_nodes": math.ceil((b - a) / epsilon) + 1,
               "note": str(error)}
        rows.append(row)
        return None, row
    distance = max(low - result.x, 0, result.x - high)
    source_value = reference(result.x)
    row = {"run": label, "group": group, "function": name, "method": method,
           "epsilon": epsilon, "budget": budget, "evaluations": result.evaluations,
           "iterations": result.iterations, "length": result.b - result.a,
           "x": result.x, "value": result.value, "Ex": distance,
           "Ef": source_value - minimum, "a": result.a, "b": result.b,
           "reason": result.reason, "seconds": time.perf_counter() - started}
    rows.append(row)
    if method == "grid":
        row["theoretical_nodes"] = math.ceil((b - a) / epsilon) + 1 if epsilon else ""
        row["actual_nodes"] = result.history[-1].get("nodes", "")
    histories[label] = result.history
    write_csv(ROOT / "results" / "histories" / (label + ".csv"), result.history)
    write_csv(ROOT / "results" / "samples" / (label + ".csv"),
              [{"x": x, "value": value} for x, value in result.samples.items()])
    if budget is not None:
        assert result.evaluations <= budget
    if name != "g" and group != "scaling":
        assert result.a <= high and result.b >= low, (label, result.a, result.b)
        if result.reason == "accuracy":
            assert distance <= epsilon * (1 + 1e-8)
    return result, row


def make_plots(rows, histories):
    plots = ROOT / "plots"
    methods = ["grid", "dichotomy", "golden", "fibonacci"]
    for field, logy in [("length", True), ("ratio", False)]:
        series = []
        for method in methods[1:]:
            trace = histories[f"accuracy_f3_{method}_1e-06"]
            lengths = [record["length"] for record in trace]
            values = lengths if field == "length" else [y / x for x, y in zip(lengths, lengths[1:])]
            series.append((method, list(range(len(values))), values))
        svg_plot(plots / (field + ".svg"), series,
                 "Сокращение интервала: f3, epsilon = 1e-6", "Итерация", "L_k" if field == "length" else "L_(k+1) / L_k", logy=logy)
    for name in ["f3", "f6"]:
        series = []
        for method in methods:
            subset = [r for r in rows if r["group"] == "accuracy" and r["function"] == name and r["method"] == method and "evaluations" in r]
            series.append((method, [r["epsilon"] for r in subset], [r["evaluations"] for r in subset]))
        svg_plot(plots / f"accuracy_cost_{name}.svg", series,
                 f"Цена точности: {name}", "epsilon_x", "N_f", logx=True, logy=True)
        for field in ["length", "Ex", "Ef"]:
            series = []
            for method in methods:
                subset = [r for r in rows if r["group"] == "budget" and r["function"] == name and r["method"] == method]
                series.append((method, [r["evaluations"] for r in subset], [r[field] for r in subset]))
            svg_plot(plots / f"budget_{field}_{name}.svg", series,
                     f"{name}: {field} при общем бюджете", "N_f", field, logy=field == "length")
    xs = [-2 + 4 * i / 800 for i in range(801)]
    svg_plot(plots / "functions.svg", [(name, xs, [FUNCTIONS[name][0](x) for x in xs]) for name in ["f1", "f2", "f3", "f4", "f5", "f6"]],
             "Исследуемые функции", "x", "f(x)")
    for a, b, suffix in [(-2, 2, "full"), (0.5, 2, "restricted")]:
        xs = [a + (b - a) * i / 800 for i in range(801)]
        svg_plot(plots / f"g_{suffix}.svg", [("g(x)", xs, [FUNCTIONS["g"][0](x) for x in xs])],
                 f"g(x) на [{a}, {b}]", "x", "g(x)")
        series = []
        for method in methods[1:]:
            trace = histories[f"multimodal_g_{method}_{suffix}"]
            series.extend([(method + " a", list(range(len(trace))), [v["a"] for v in trace]),
                           (method + " b", list(range(len(trace))), [v["b"] for v in trace])])
        svg_plot(plots / f"g_intervals_{suffix}.svg", series,
                 f"Границы интервалов для g: {suffix}", "Итерация", "Граница интервала")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        from verify import main as verify_main
        verify_main()
        return
    for directory in ["results/histories", "results/samples", "plots"]:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows, histories = [], {}
    for name in ["f1", "f2", "f3", "f4", "f5", "f6"]:
        for epsilon in [1e-2, 1e-4, 1e-6]:
            for method in ["grid", "dichotomy", "golden", "fibonacci"]:
                run_case(rows, histories, "accuracy", name, method, epsilon=epsilon)
    for name in ["f0", "boundary"]:
        for method in ["grid", "dichotomy", "golden", "fibonacci"]:
            run_case(rows, histories, "special", name, method, epsilon=1e-4)
    for name in ["f3", "f6"]:
        for budget in [10, 20, 40]:
            for method in ["grid", "dichotomy", "golden", "fibonacci"]:
                run_case(rows, histories, "budget", name, method, budget=budget)
    for a, b, suffix in [(-2, 2, "full"), (0.5, 2, "restricted")]:
        for method in ["grid", "dichotomy", "golden", "fibonacci"]:
            result, row = run_case(rows, histories, "multimodal", "g", method, epsilon=1e-4, a=a, b=b, suffix=suffix)
            if result:
                loss = next((record for record in result.history if not record["a"] <= 1.2 <= record["b"]), None)
                row["first_lost_iteration"] = loss["iteration"] if loss else ""
                if loss and "c" in loss:
                    row.update({"lost_c": loss["c"], "lost_d": loss["d"], "lost_fc": loss["fc"], "lost_fd": loss["fd"]})
    scaling_checks = []
    for name in ["f3", "f5"]:
        base = histories[f"accuracy_{name}_golden_1e-06"]
        source = FUNCTIONS[name][0]
        for amplitude in [1e-12, 1.0, 1e12]:
            for offset in [0.0, 1e16]:
                result, row = run_case(rows, histories, "scaling", name, "golden", epsilon=1e-6,
                                       function=lambda x, f=source, A=amplitude, B=offset: A * f(x) + B,
                                       suffix=f"A{amplitude}_B{offset}")
                row.update({"A": amplitude, "B": offset})
                mismatch = next((i for i, (r, s) in enumerate(zip(base, result.history)) if r.get("decision") != s.get("decision")), None)
                row["first_changed_decision"] = mismatch if mismatch is not None else ""
                if mismatch is not None:
                    record = result.history[mismatch]
                    with localcontext() as context:
                        context.prec = 80
                        dc = Decimal.from_float(record["c"]) - Decimal("0.37")
                        dd = Decimal.from_float(record["d"]) - Decimal("0.37")
                        power = 2 if name == "f3" else 4
                        vc = Decimal(str(amplitude)) * dc ** power + Decimal(str(offset))
                        vd = Decimal(str(amplitude)) * dd ** power + Decimal(str(offset))
                        scaling_checks.append({"run": row["run"], "iteration": mismatch,
                                               "c": record["c"], "d": record["d"],
                                               "float_fc": record["fc"], "float_fd": record["fd"],
                                               "decimal_fc": str(vc), "decimal_fd": str(vd),
                                               "decimal_difference": str(vc - vd)})
    for name in ["f3", "f4", "f5"]:
        for epsilon in [1e-4, 1e-6]:
            for method in ["golden", "brent"]:
                result, row = run_case(rows, histories, "brent", name, method, epsilon=epsilon)
                row["parabolic_steps"] = sum(record.get("step_type") == "parabolic" for record in result.history)
                row["golden_steps"] = sum(record.get("step_type") == "golden" for record in result.history)
    write_csv(ROOT / "results" / "all_results.csv", rows)
    for group in sorted(set(r["group"] for r in rows)):
        write_csv(ROOT / "results" / (group + ".csv"), [r for r in rows if r["group"] == group])
    write_csv(ROOT / "results" / "scaling_decimal.csv", scaling_checks)
    make_plots(rows, histories)
    metadata = {"python": sys.version, "platform": platform.platform(),
                "runs": len(rows), "elapsed_seconds": time.perf_counter() - started,
                "external_libraries": [], "plot_format": "SVG"}
    (ROOT / "results" / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    from report import build_report
    build_report(rows, histories, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
