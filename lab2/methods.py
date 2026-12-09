from dataclasses import dataclass
import math


@dataclass
class Result:
    x: float
    value: float
    a: float
    b: float
    iterations: int
    evaluations: int
    reason: str
    history: list
    samples: dict


class Oracle:
    def __init__(self, function, budget=None):
        self.function = function
        self.budget = budget
        self.values = {}

    def __call__(self, x):
        if x not in self.values:
            if self.budget is not None and len(self.values) >= self.budget:
                raise RuntimeError("Исчерпан бюджет")
            value = float(self.function(x))
            if not math.isfinite(value):
                raise ValueError("Значение функции должно быть конечным")
            self.values[x] = value
        return self.values[x]

    def allowed(self, points):
        new = len(set(points) - self.values.keys())
        return self.budget is None or len(self.values) + new <= self.budget - 1


def setup(function, a, b, epsilon, budget):
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise ValueError("Нужен конечный интервал a < b")
    if epsilon is not None and (not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("epsilon должна быть положительной")
    if budget is not None and (not isinstance(budget, int) or budget < 3):
        raise ValueError("Бюджет должен быть целым и не меньше 3")
    if epsilon is None and budget is None:
        raise ValueError("Нужна точность или бюджет")
    oracle = Oracle(function, budget)
    oracle(a)
    oracle(b)
    history = [{"iteration": 0, "a": a, "b": b, "length": b - a,
                "evaluations": 2, "step_type": "initial"}]
    return oracle, history


def accurate(a, b, epsilon):
    return epsilon is not None and b - a <= 2 * epsilon


def finish(oracle, a, b, history, reason, epsilon):
    x = a + (b - a) / 2
    value = oracle(x)
    if accurate(a, b, epsilon):
        reason = "accuracy"
    return Result(x, value, a, b, len(history) - 1, len(oracle.values),
                  reason, history, dict(oracle.values))


def record(history, oracle, old_a, old_b, a, b, c, d, fc, fd, kind):
    history.append({"iteration": len(history), "before_a": old_a,
                    "before_b": old_b, "a": a, "b": b, "length": b - a,
                    "c": c, "d": d, "fc": fc, "fd": fd,
                    "decision": "left" if fc <= fd else "right",
                    "evaluations": len(oracle.values), "step_type": kind})


def grid_search(function, a, b, epsilon=None, budget=None, limit=100000):
    oracle, history = setup(function, a, b, epsilon, budget)
    if accurate(a, b, epsilon):
        return finish(oracle, a, b, history, "accuracy", epsilon)
    needed = math.ceil((b - a) / epsilon) + 1 if epsilon else None
    nodes = needed if budget is None else budget - 1
    if needed is not None and budget is not None:
        nodes = min(nodes, needed)
    if nodes + 1 > limit:
        raise OverflowError(f"Превышен лимит: {nodes} узлов, до {nodes + 1} вычислений")
    points = [a + (b - a) * i / (nodes - 1) for i in range(nodes)]
    points[0], points[-1] = a, b
    if (epsilon is not None and needed <= nodes
            and any(points[min(nodes - 1, i + 1)] - points[max(0, i - 1)] > 2 * epsilon
                    for i in range(nodes))
            and (budget is None or nodes < budget - 1)):
        nodes += 1
        if nodes + 1 > limit:
            raise OverflowError(f"Превышен лимит: {nodes} узлов, до {nodes + 1} вычислений")
        points = [a + (b - a) * i / (nodes - 1) for i in range(nodes)]
        points[0], points[-1] = a, b
    for x in points:
        oracle(x)
    index = min(range(nodes), key=lambda i: oracle.values[points[i]])
    new_a = points[max(0, index - 1)]
    new_b = points[min(nodes - 1, index + 1)]
    history.append({"iteration": 1, "before_a": a, "before_b": b,
                    "a": new_a, "b": new_b, "length": new_b - new_a,
                    "evaluations": len(oracle.values), "step_type": "grid",
                    "nodes": nodes, "best_node": points[index]})
    return finish(oracle, new_a, new_b, history,
                  "budget" if budget else "rounding", epsilon)


def dichotomy(function, a, b, epsilon=None, budget=None, delta=None):
    oracle, history = setup(function, a, b, epsilon, budget)
    delta = delta if delta is not None else (epsilon / 4 if epsilon else (b - a) * 1e-12)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta должна быть положительной")
    if epsilon is not None and delta >= epsilon:
        raise ValueError("Для достижения точности нужно delta < epsilon")
    reason = "rounding"
    while not accurate(a, b, epsilon):
        middle = a + (b - a) / 2
        c, d = middle - delta, middle + delta
        if not a < c < d < b:
            break
        if not oracle.allowed([c, d]):
            reason = "budget"
            break
        fc, fd = oracle(c), oracle(d)
        old_a, old_b = a, b
        if fc <= fd:
            b = d
        else:
            a = c
        record(history, oracle, old_a, old_b, a, b, c, d, fc, fd, "dichotomy")
    return finish(oracle, a, b, history, reason, epsilon)


def golden_search(function, a, b, epsilon=None, budget=None):
    oracle, history = setup(function, a, b, epsilon, budget)
    rho = (math.sqrt(5) - 1) / 2
    c, d = a + (1 - rho) * (b - a), a + rho * (b - a)
    reason = "rounding"
    while not accurate(a, b, epsilon):
        if not a < c < d < b:
            break
        if not oracle.allowed([c, d]):
            reason = "budget"
            break
        fc, fd = oracle(c), oracle(d)
        old_a, old_b = a, b
        if fc <= fd:
            b = d
            next_c, next_d = a + (1 - rho) * (b - a), c
        else:
            a = c
            next_c, next_d = d, a + rho * (b - a)
        record(history, oracle, old_a, old_b, a, b, c, d, fc, fd, "golden")
        c, d = next_c, next_d
    return finish(oracle, a, b, history, reason, epsilon)


def fibonacci_search(function, a, b, epsilon=None, budget=None):
    oracle, history = setup(function, a, b, epsilon, budget)
    if accurate(a, b, epsilon):
        return finish(oracle, a, b, history, "accuracy", epsilon)
    length = b - a
    numbers = [0, 1, 1, 2]
    if epsilon:
        eta = epsilon * 1e-3
        while numbers[-1] < length / (2 * epsilon - eta):
            numbers.append(numbers[-1] + numbers[-2])
        n = len(numbers) - 1
    else:
        n = max(3, budget - 2)
        while len(numbers) <= n:
            numbers.append(numbers[-1] + numbers[-2])
        eta = length / numbers[n] * 1e-6
    if budget is not None:
        n = min(n, budget - 2)
    if n < 3:
        return finish(oracle, a, b, history, "budget", epsilon)
    m = n
    c = a + numbers[m - 2] / numbers[m] * length
    d = a + numbers[m - 1] / numbers[m] * length
    reason = "schedule_complete"
    pivot = c
    while m > 3 and not accurate(a, b, epsilon):
        if not a < c < d < b:
            reason = "rounding"
            break
        if not oracle.allowed([c, d]):
            reason = "budget"
            break
        fc, fd = oracle(c), oracle(d)
        old_a, old_b = a, b
        if fc <= fd:
            b = d
            pivot = c
            m -= 1
            next_c, next_d = a + numbers[m - 2] / numbers[m] * (b - a), c
        else:
            a = c
            pivot = d
            m -= 1
            next_c, next_d = d, a + numbers[m - 1] / numbers[m] * (b - a)
        record(history, oracle, old_a, old_b, a, b, c, d, fc, fd, "fibonacci")
        c, d = next_c, next_d
    if m == 3 and not accurate(a, b, epsilon) and reason == "schedule_complete":
        c = pivot
        d = max(math.nextafter(c, b), c + eta)
        if not a < c < d < b:
            reason = "rounding"
        elif not oracle.allowed([c, d]):
            reason = "budget"
        else:
            fc, fd = oracle(c), oracle(d)
            old_a, old_b = a, b
            if fc <= fd:
                b = d
            else:
                a = c
            record(history, oracle, old_a, old_b, a, b, c, d, fc, fd, "fibonacci_terminal")
    if budget is not None and not accurate(a, b, epsilon) and reason == "schedule_complete":
        reason = "budget"
    return finish(oracle, a, b, history, reason, epsilon)


def brent_search(function, a, b, epsilon=None, budget=None):
    oracle, history = setup(function, a, b, epsilon, budget)
    if accurate(a, b, epsilon):
        return finish(oracle, a, b, history, "accuracy", epsilon)
    golden = (3 - math.sqrt(5)) / 2
    x = a + golden * (b - a)
    if not oracle.allowed([x]):
        return finish(oracle, a, b, history, "budget", epsilon)
    fx = oracle(x)
    w = v = x
    fw = fv = fx
    previous = b - a
    reason = "rounding"
    while not accurate(a, b, epsilon):
        margin = max(4 * math.ulp(x), math.ulp(a), math.ulp(b))
        kind = "golden"
        u = None
        if len({x, w, v}) == 3:
            slope = (fw - fx) / (w - x)
            curvature = ((fv - fw) / (v - w) - slope) / (v - x)
            if curvature > 0 and math.isfinite(curvature):
                candidate = (x + w) / 2 - slope / (2 * curvature)
                if (a + margin < candidate < b - margin
                        and margin < abs(candidate - x) < 0.5 * abs(previous)):
                    u, kind = candidate, "parabolic"
        if u is None:
            edge = a if x >= a + (b - a) / 2 else b
            u = x + golden * (edge - x)
        if not a < u < b or u == x:
            break
        if not oracle.allowed([u]):
            reason = "budget"
            break
        fu = oracle(u)
        old_a, old_b = a, b
        old_x = x
        if fu < fx or (fu == fx and u < x):
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        c, d = sorted([old_x, u])
        record(history, oracle, old_a, old_b, a, b, c, d,
               oracle.values[c], oracle.values[d], kind)
        previous = u - old_x
    return finish(oracle, a, b, history, reason, epsilon)


METHODS = {"grid": grid_search, "dichotomy": dichotomy, "golden": golden_search,
           "fibonacci": fibonacci_search, "brent": brent_search}
