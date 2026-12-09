import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from charts import histogram, line_chart
from model import (
    condition_details, count_fastpow, count_iter, count_naive, count_sp_fastpow,
    count_sp_iter, count_sp_naive, perturbations, relative_input_change,
    residue_counts, sparse_exponents,
)
from verify import run_checks


BASE = Path(__file__).resolve().parent
DATA = BASE / "results"
FIGURES = BASE / "figures"


def save_csv(name, rows):
    path = DATA / name
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(function, a, b, c):
    start = time.perf_counter()
    value = function(a, b, c)
    elapsed = time.perf_counter() - start
    repeats = 3 if elapsed > 0.05 else 5
    batch = max(1, min(1000, int(0.025 / max(elapsed, 1e-9))))
    samples = [elapsed] if batch == 1 else []
    while len(samples) < repeats:
        start = time.perf_counter()
        for _ in range(batch):
            other = function(a, b, c)
        duration = (time.perf_counter() - start) / batch
        assert other == value
        samples.append(duration)
    return statistics.median(samples), value, len(samples), batch


def full_benchmark():
    rows = []
    for b in (100, 300, 1000, 3000, 10000):
        values = []
        for function in (count_naive, count_fastpow, count_iter):
            elapsed, value, repeats, batch = measure(function, 2, b, 1)
            rows.append({"a": 2, "b": b, "c": 1, "method": function.__name__, "seconds": elapsed, "N": value, "samples": repeats, "calls_per_sample": batch})
            values.append(value)
        assert len(set(values)) == 1
    save_csv("full_timing.csv", rows)
    series = [(name, [(r["b"], r["seconds"]) for r in rows if r["method"] == name]) for name in ("count_naive", "count_fastpow", "count_iter")]
    line_chart(FIGURES / "full_timing.svg", "Полный диапазон: фактическое время", series, "b (логарифмическая шкала)", "Время, с (логарифмическая шкала)", True, True)
    return rows


def sparse_benchmark():
    rows = []
    anchors = {}
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        for function in (count_sp_naive, count_sp_fastpow, count_sp_iter):
            name = function.__name__
            if name in anchors and name != "count_sp_fastpow":
                old_b, old_time = anchors[name]
                factor = sum(sparse_exponents(b)) / sum(sparse_exponents(old_b)) if name == "count_sp_naive" else (b - 1) / (old_b - 1)
                estimate = old_time * factor
            else:
                estimate = 0.0
            if estimate > 60:
                rows.append({"a": 2, "b": b, "c": 1, "method": name, "status": "не выполнять", "seconds": "", "estimated_seconds": estimate, "N": "", "anchor_b": anchors[name][0]})
            else:
                elapsed, value, repeats, batch = measure(function, 2, b, 1)
                anchors[name] = (b, elapsed)
                rows.append({"a": 2, "b": b, "c": 1, "method": name, "status": "измерено", "seconds": elapsed, "estimated_seconds": "", "N": value, "anchor_b": ""})
    save_csv("sparse_timing.csv", rows)
    line_chart(FIGURES / "sparse_timing.svg", "Разреженная модель: фактическое время", [(name, [(r["b"], r["seconds"]) for r in rows if r["method"] == name and r["status"] == "измерено"]) for name in ("count_sp_naive", "count_sp_fastpow", "count_sp_iter")], "b (логарифмическая шкала)", "Время, с (логарифмическая шкала)", True, True)
    return rows


def local_tables():
    rows = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                p = (a, b, c)
                n = count_iter(*p)
                row = {"a": a, "b": b, "c": c, "N": n}
                for label, q in perturbations(p):
                    row[label] = count_iter(*q)
                rows.append(row)
    save_csv("perturbation_tables.csv", rows)
    selected = ((2, 7, 3), (2, 7, 4), (3, 11, 1), (0, 7, 0), (0, 7, 1), (1, 4, 3), (5, 13, 1), (3, 17, 0), (10, 49, 0), (1, 50, 1))
    kappa_rows, detail_rows = [], []
    for p in selected:
        value, details = condition_details(p)
        largest = next(row for row in details if row[3] == value)
        kappa_rows.append({"a": p[0], "b": p[1], "c": p[2], "N": count_iter(*p), "kappa_exact": str(value), "kappa": float(value), "worst_label": largest[0], "worst_point": str(largest[1])})
        for label, q, n, score in details:
            detail_rows.append({"a": p[0], "b": p[1], "c": p[2], "label": label, "a_new": q[0], "b_new": q[1], "c_new": q[2], "N": count_iter(*p), "N_new": n, "relative_input_change": str(relative_input_change(p, q)), "S_exact": str(score), "S": float(score)})
    save_csv("ten_points.csv", kappa_rows)
    save_csv("ten_points_details.csv", detail_rows)
    zero_rows = []
    for p in ((2, 7, 3), (2, 7, 5), (3, 11, 2)):
        assert count_iter(*p) == 0
        for label, q in perturbations(p):
            n = count_iter(*q)
            if n > 0 and max(abs(v - u) for u, v in zip(p, q)) == 1:
                score = Fraction(n, 1) / relative_input_change(p, q)
                zero_rows.append({"p": str(p), "label": label, "p_new": str(q), "N": 0, "N_new": n, "S_strict": "+inf", "S_regularized": str(score)})
                break
    assert len(zero_rows) == 3
    save_csv("zero_transitions.csv", zero_rows)
    return rows, kappa_rows, zero_rows


def mini_research():
    distributions = {(a, b): residue_counts(a, b) for b in range(2, 52) for a in range(b)}
    model = lambda a, b, c: distributions[a, b][c]
    frequencies = Counter()
    fractions = []
    rows = []
    worst_p = None
    worst_score = Fraction(-1)
    stable = None
    for b in range(2, 51):
        changed_points = 0
        changed_edges = 0
        directed_edges = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                n = model(*p)
                frequencies[n] += 1
                score, details = condition_details(p, model)
                changes = sum(value != n for _, _, value, _ in details)
                changed_points += changes > 0
                changed_edges += changes
                directed_edges += len(details)
                if score > worst_score:
                    worst_score, worst_p = score, p
                if stable is None and b > 2 and changes == 0:
                    stable = p
                rows.append({"a": a, "b": b, "c": c, "N": n, "kappa_exact": str(score), "kappa": float(score), "changed_neighbors": changes})
        fractions.append({"b": b, "points": b*b, "points_with_any_change": changed_points, "fraction_any_change": changed_points / (b*b), "directed_edges": directed_edges, "changed_edges": changed_edges, "fraction_changed_edges": changed_edges / directed_edges})
    save_csv("all_points_b_le_50.csv", rows)
    save_csv("changed_fraction.csv", fractions)
    save_csv("N_distribution.csv", [{"N": n, "count": frequencies[n]} for n in range(max(frequencies) + 1)])
    histogram(FIGURES / "N_histogram.svg", frequencies)
    line_chart(FIGURES / "changed_fraction.svg", "Изменения N при допустимых возмущениях", [("Хотя бы один скачок", [(r["b"], r["fraction_any_change"]) for r in fractions]), ("Изменившиеся переходы", [(r["b"], r["fraction_changed_edges"]) for r in fractions])], "b", "Доля")
    summary = {"points": sum(frequencies.values()), "N_zero": frequencies[0], "N_ge_2": sum(v for n, v in frequencies.items() if n >= 2), "worst_point": worst_p, "worst_kappa": str(worst_score), "stable_point": stable}
    return summary


def sparse_conditions():
    rows = []
    for b in (10**6, 10**9, 10**12):
        for a in (2, 3):
            p = (a, b, 1)
            score, details = condition_details(p, count_sp_fastpow)
            for label, q, value, s in details:
                rows.append({"a": a, "b": b, "c": 1, "N": count_sp_fastpow(*p), "label": label, "a_new": q[0], "b_new": q[1], "c_new": q[2], "N_new": value, "S_exact": str(s), "S": float(s), "kappa_exact": str(score)})
    save_csv("sparse_conditions.csv", rows)
    return rows


def md_table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def slope(points):
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum((x - mean_x)**2 for x in xs)


def write_report(checks, full, sparse, tables, kappas, zeros, mini, conditions, metadata):
    timings = {(r["method"], r["b"]): r["seconds"] for r in full}
    slopes = {name: slope([(r["b"], r["seconds"]) for r in full if r["method"] == name]) for name in ("count_naive", "count_fastpow", "count_iter")}
    ratio = timings["count_naive", 10000] / timings["count_iter", 10000]
    extrapolation = timings["count_naive", 10000] * 100
    checked = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    check_table = md_table(["(a, b, c)", "В задании", "naive", "fastpow", "iter"], [(str((a,b,c)), supplied, count_naive(a,b,c), count_fastpow(a,b,c), count_iter(a,b,c)) for a,b,c,supplied in checked])
    full_table = md_table(["b", "naive, с", "fastpow, с", "iter, с"], [(b, *(f"{timings[name,b]:.6g}" for name in ("count_naive", "count_fastpow", "count_iter"))) for b in (100,300,1000,3000,10000)])
    sparse_lookup = {(r["method"], r["b"]): r for r in sparse}
    def sparse_cell(name, b):
        row = sparse_lookup[name, b]
        return f"{row['seconds']:.6g}" if row["status"] == "измерено" else f"не выполнять; оценка {row['estimated_seconds']:.3g} с"
    sparse_table = md_table(["b", "sp_naive", "sp_fastpow", "sp_iter"], [(b, *(sparse_cell(name,b) for name in ("count_sp_naive","count_sp_fastpow","count_sp_iter"))) for b in (10**3,10**5,10**7,10**9,10**12,10**15)])
    examples = []
    for a,b in ((2,7),(3,11),(5,13)):
        candidates = [r for r in tables if r['a']==a and r['b']==b and r['N'] != r['c+1']]
        examples.append(candidates[0])
    jump_table = md_table(["(a,b,c)", "N", "N(c+1)", "N(a-1)", "N(a+1)", "N(b-1)", "N(b+1)"], [(str((r['a'],r['b'],r['c'])),r['N'],r['c+1'],r['a-1'],r['a+1'],r['b-1'],r['b+1']) for r in examples])
    ten_table = md_table(["(a,b,c)", "N", "κlab", "Наихудшее возмущение", "Новая точка"], [(str((r['a'],r['b'],r['c'])),r['N'],r['kappa_exact'],r['worst_label'],r['worst_point']) for r in kappas])
    zero_table = md_table(["p", "p′", "N(p)", "N(p′)", "S строго", "S регулярно"], [(r['p'],r['p_new'],0,r['N_new'],r['S_strict'],r['S_regularized']) for r in zeros])
    sparse_summary = []
    for b in (10**6,10**9,10**12):
        for a in (2,3):
            selected = [r for r in conditions if r['a']==a and r['b']==b]
            worst = max(selected,key=lambda r:r['S'])
            sparse_summary.append((str((a,b,1)),worst['N'],worst['kappa_exact'],worst['label'],worst['N_new']))
    all_six = list(perturbations(tuple(mini['stable_point'])))
    stable_table = md_table(["Возмущение", "p′", "N(p′)"], [(label,str(q),count_iter(*q)) for label,q in all_six])
    content = f'''# Лабораторная работа 1

## Число обусловленности и чувствительность дискретной модели

### 1. Постановка и соглашения

Исследуется число N(a,b,c) показателей y из {{0,…,b−1}}, для которых a^y ≡ c (mod b). Область параметров: b ≥ 2, 0 ≤ a,c < b; принято 0^0 = 1. Результат модели — количество подходящих показателей, а не один найденный y.

Все вычисления реализованы стандартной библиотекой Python. NumPy, SciPy и готовые численные алгоритмы не используются. Графики записываются непосредственно в SVG; это не добавляет вычислительных зависимостей. Основные функции и расчёт чувствительности находятся в `model.py`, воспроизводимые эксперименты — в `run_experiments.py`.

### 2. Три реализации и корректность

`count_naive` заново начинает с остатка 1 для каждого y и выполняет ровно y модульных умножений. `count_fastpow` вызывает встроенное `pow(a,y,b)` отдельно для каждого y. `count_iter` хранит текущий остаток и использует равенство a^(y+1) mod b = ((a^y mod b)·a) mod b. Последнее ненужное умножение после y=b−1 не выполняется.

{check_table}

В двух строках исходной проверочной таблицы есть ошибки. При a=3,b=11 последовательность начинается 1,3,9,5,4 и повторяется с периодом 5; единица получается при y=0,5,10, поэтому ответ равен 3. При a=0,b=7 показатель y=0 даёт 1, а все шесть y=1,…,6 дают 0, поэтому N(0,7,0)=6 и N(0,7,1)=1. Для (2,7,4) подходят y=2,5; для (2,7,3) не подходит ни один показатель.

Автоматическая проверка охватывает {checks['full_cases']} полных моделей для всех a,c при 2≤b≤24 и {checks['sparse_cases']} разреженных моделей, включая b=499,500,501,1000,10000,100000 и четыре пары a,c. Проверено {checks['binary_cases']} двоичных возведений в степень, граничные параметры, нулевые показатели, нормализация возмущений и неравенство κlab ≥ S для каждого соседа. Ответы всех трёх требуемых реализаций совпали. Результаты крупных разреженных проверок сохранены в `results/sparse_correctness.csv`.

### 3. Число операций и сложность

Для наивной реализации полный диапазон требует суммы 0+1+…+(b−1)=b(b−1)/2 модульных умножений. Для разреженного множества требуются ∑(y∈Y)y умножений, не более k(b−1).

В явной реализации двоичного алгоритма `binary_mod_power` при y>0 число умножений равно popcount(y)+floor(log2 y): popcount(y) умножений результата и floor(log2 y) возведений основания в квадрат. При y=0 умножений нет. Поэтому сумма по полному диапазону имеет порядок b log b, а по k показателям — k log b. Эта точная формула относится к приведённому двоичному алгоритму, а не к внутренней реализации CPython `pow`, которая может использовать дополнительные оптимизации.

Итеративный алгоритм делает b−1 модульных умножений и b проверок. Разреженная итеративная версия по условию также сканирует весь диапазон, поэтому число умножений остаётся b−1; проверка принадлежности реализована через множество.

| Реализация | Полный диапазон | Разреженный диапазон |
| --- | --- | --- |
| Наивная | O(b²) | O(kb) |
| Быстрое возведение | O(b log b) | O(k log b) |
| Итеративная | O(b) | O(b), полный проход |

Это оценки количества модульных умножений при условно постоянной стоимости операции. Стоимость арифметики длинных целых зависит от числа бит b. Память полных версий O(1), у разреженных версий O(k) для Y.

На полном диапазоне итеративная версия асимптотически лучше. При b≫k log b сканирование всего диапазона становится существенно дороже независимых быстрых возведений в степень. `pow(a,y,b)` в CPython выполняется в C и имеет меньшую константу, чем питоновские циклы, но не является операцией O(1). Различие языка внутреннего цикла не меняет асимптотического сравнения.

### 4. Полный диапазон: время

Входы a=2,c=1. Среда: Python {metadata['python']}, {metadata['platform']}. Использован `time.perf_counter`, медиана 3 замеров для дорогих вызовов и 5 замеров для коротких. Короткие вызовы объединены в серии, время серии поделено на число вызовов. Создание графиков и проверка корректности не входят в измерение. Значения времени зависят от загрузки компьютера.

{full_table}

![Время полного перебора](figures/full_timing.svg)

Оценка наклона методом наименьших квадратов по всем пяти точкам в координатах ln b, ln t: naive — {slopes['count_naive']:.3f}, fastpow — {slopes['count_fastpow']:.3f}, iter — {slopes['count_iter']:.3f}. Наивный метод показывает квадратичный рост; у быстрого метода фактор log b даёт наклон немного выше единицы. У итеративного метода ожидается линейный рост. На коротких интервалах на оценку влияют накладные расходы и шум.

При b=10000 наивная версия медленнее итеративной примерно в {ratio:.1f} раза. Квадратичная экстраполяция на b=100000 даёт {extrapolation:.2f} с для одного вызова: t(100000)≈t(10000)·(100000/10000)². Этот замер полного наивного диапазона не запускался: он существенно дороже уже достаточного для проверки роста эксперимента. Это прогноз, а не измерение.

### 5. Регуляризованная чувствительность

Для p=(a,b,c), q=p′ знаменатель равен d(p,q)=max_i(|q_i−p_i|/max(|p_i|,1)). Чувствительность S=|N(q)−N(p)|/[max(N(p),1)·d(p,q)]. Для κlab берётся максимум по допустимым изменениям a±1,c±1 по модулю b и b±1 с приведением a,c к новому модулю. При b=2 сосед b−1 недопустим. Нулевой знаменатель пропускается.

После перехода через границу модуля в норму подставляется фактическая разность координат. Например, переход a=0→b−1 имеет |Δa|=b−1, а не 1. При изменении b иногда одновременно меняются нормализованные a и c; это также учтено в максимуме. Для устранения ошибок округления значения S и κlab хранятся как рациональные `Fraction`.

Полные таблицы для всех c, a∈{{2,3,5}}, b∈{{7,11,13,17}} содержат {len(tables)} строк и находятся в `results/perturbation_tables.csv`. Примеры скачков:

{jump_table}

Изменение b воздействует одновременно на модуль остатков и на допустимый диапазон y. Поэтому его влияние может быть особенно сильным: например, ниже переход b=49→50 превращает отсутствие решений в 48 решений. Однако это не универсальное неравенство между всеми возмущениями: в отдельной точке изменение a или c может оказаться сильнее изменения b.

### 6. Десять точек и случаи N=0

{ten_table}

Среди выбранных точек максимум достигается в (10,49,0). Сравнение нулевых и ненулевых ответов показывает, что наличие решения само по себе не определяет устойчивость: при N=0 возможны и κlab=0, и большой скачок. При N>0 деление на N уменьшает относительный скачок по сравнению с той же абсолютной разностью при N=0 или 1.

{zero_table}

Во всех трёх случаях N(p)=0 и N(p′)>0. Обычное относительное изменение выхода |ΔN|/|N(p)| не определено как конечное число; в расширенном смысле оно равно +∞. Регуляризация заменяет нулевой масштаб выхода единицей, поэтому даёт приведённые конечные значения. Они являются значениями выбранной регуляризованной меры, а не исходной строгой относительной чувствительности.

### 7. Полный перебор при b≤50

Исследована вся область 2≤b≤50, 0≤a,c<b: {mini['points']} точек. Точек с N=0: {mini['N_zero']}; с N≥2: {mini['N_ge_2']}. Для расчёта соседей дополнительно построены распределения при b=51, но эти точки не включены в статистику исследуемой области.

Максимум κlab={mini['worst_kappa']} достигается в p={tuple(mini['worst_point'])}. Здесь N(p)=0. Для p′=(10,50,0) все y≥2 дают 0 по модулю 50, поэтому N(p′)=48; относительное изменение входа равно 1/49, откуда S=48·49=2352. Это первая точка максимума в порядке перебора; утверждение о единственности максимума не делается.

Пример полной устойчивости: p={tuple(mini['stable_point'])}, N={count_iter(*mini['stable_point'])}, κlab=0. Все шесть проверок:

{stable_table}

![Распределение числа решений](figures/N_histogram.svg)

На гистограмме вертикальная шкала log10(частота+1), чтобы одновременно видеть наиболее частые N=0 и редкие большие значения. Точные частоты приведены в `results/N_distribution.csv`.

![Доли скачков](figures/changed_fraction.svg)

Формулировка «доля точек с ΔN≠0» требует выбора способа агрегации нескольких возмущений. Основной показатель — доля точек, для которых хотя бы одно допустимое возмущение меняет N. Дополнительно приведена доля изменяющих ответ направленных переходов среди всех допустимых переходов. При b=2 на точку приходится пять направлений, при остальных b — шесть. Точные данные находятся в `results/changed_fraction.csv`, все индивидуальные результаты — в `results/all_points_b_le_50.csv`.

### 8. Разреженная модель

Использовано множество Y(b)={{floor(i(b−1)/499): i=0,…,499}}. При b≥500 оно содержит ровно 500 различных показателей, включая 0 и b−1. При b<500 возникают повторения, и математическое множество содержит b элементов; повторяющиеся показатели не должны учитываться несколько раз. Для построения показателей используются только целые операции, что важно при b=10^15.

Три функции отличаются способом вычисления остатков; `count_sp_iter` намеренно выполняет полный проход по b показателям, как требует задание. Утверждение, что инкрементальный переход между разреженными показателями вообще невозможен, слишком сильное: для разрыва d можно умножить накопленный остаток на a^d mod b. Невозможен переход одним умножением на a, как для соседних показателей. Такая дополнительная оптимизация не подменяет требуемые три реализации.

### 9. Разреженные замеры и экстраполяция

Параметры a=2,c=1,k=500. В следующей таблице обычные числа — фактические секунды. Пометки «не выполнять» означают, что расчёт не запускался: по последнему измеренному значению той же функции прогноз превышает 60 с. Для naive прогноз масштабируется по точному числу ∑Y, для iter — по b−1. Это приближённые оценки без гарантии точности для арифметики больших целых.

{sparse_table}

![Время разреженной модели](figures/sparse_timing.svg)

На графике показаны только реальные измерения; прогнозы из таблицы не изображаются как измеренные данные. Число показателей у fastpow неизменно, поэтому увеличение b повышает время значительно слабее, чем линейно. Для очень больших b дополнительно возрастает стоимость длинной арифметики.

### 10. Обусловленность разреженной модели

Оценка рассчитана той же формулой, но с Nsp вместо N. Взяты две фиксированные серии (a,c)=(2,1) и (3,1). На каждом входе перебраны все шесть направлений; полный состав сравнений находится в `results/sparse_conditions.csv`.

{md_table(['(a,b,c)','Nsp','κlab','Худшее направление','Nsp(p′)'], sparse_summary)}

Оценки не обязаны монотонно зависеть от b: изменение модуля меняет арифметику остатков, а также само множество Y(b). При большом b знаменатель перехода b→b±1 может иметь порядок 1/b, поэтому даже изменение ответа на единицу способно дать κlab порядка b. Большое число здесь характеризует выбранную относительную нормировку и конкретные соседние входы.

### 11. Проверка утверждения для b=10^12,c=1

Утверждение «Nsp(a,10^12,1)=1 для любого a» неверно. Показатель y=0 действительно всегда даёт одно решение, но из этого не следует отсутствие остальных. Контрпример a=1: 1^y=1 для всех 500 показателей из Y, поэтому Nsp=500. Ещё один контрпример a=b−1: остаток равен 1 при чётном y; в Y имеется {count_sp_fastpow(10**12-1,10**12,1)} таких показателей.

Для a=2, использованного в основном эксперименте, утверждение верно: любое положительное y даёт чётное 2^y и не может быть сравнимо с нечётной единицей по чётному модулю. Более общо, если gcd(a,b)>1, то для положительного y остаток не может быть единицей: общий простой делитель делил бы одновременно a^y и a^y−1. Поэтому единственное решение — y=0. При b=10^12 это включает все a, делящиеся на 2 или 5. Для взаимно простых a нужны дополнительные сведения о порядке a по модулю b и о показателях Y; общего ответа 1 нет.

### 12. Выводы

Полный перебор выгодно выполнять накоплением остатков; для небольшого фиксированного набора показателей выгоднее независимое быстрое возведение в степень. Изменение числа решений дискретно и может быть скачкообразным, поэтому производная здесь не заменяет перебор допустимых соседей. Регуляризация позволяет работать с нулевым ответом, но меняет смысл относительной меры. В исследованной области максимум локальной регуляризованной оценки равен 2352; устойчивые точки тоже существуют. Все расхождения с исходной методичкой объяснены через определение модели, без изменения ожидаемых результатов под ошибочные строки.
'''
    (BASE / "REPORT.md").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-report", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if args.refresh_report:
        saved = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
        write_report(**saved)
        return
    start = time.perf_counter()
    checks = run_checks()
    save_csv("sparse_correctness.csv", checks.pop("sparse_results"))
    full = full_benchmark()
    sparse = sparse_benchmark()
    tables, kappas, zeros = local_tables()
    mini = mini_research()
    conditions = sparse_conditions()
    metadata = {"python": platform.python_version(), "platform": platform.platform(), "total_seconds": time.perf_counter() - start, "timer": "time.perf_counter", "time_limit_per_planned_call": 60}
    saved = dict(checks=checks, full=full, sparse=sparse, tables=tables, kappas=kappas, zeros=zeros, mini=mini, conditions=conditions, metadata=metadata)
    (DATA / "summary.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(**saved)
    print(json.dumps({"checks": checks, "mini": mini, "metadata": metadata}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
