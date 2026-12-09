from fractions import Fraction


K = 500


def validate(a: int, b: int, c: int) -> None:
    if any(type(value) is not int for value in (a, b, c)):
        raise TypeError("Параметры должны быть целыми числами")
    if b < 2 or not 0 <= a < b or not 0 <= c < b:
        raise ValueError("Требуется b >= 2 и 0 <= a, c < b")


def count_naive(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    total = 0
    for y in range(b):
        residue = 1
        for _ in range(y):
            residue = residue * a % b
        total += residue == c
    return total


def count_fastpow(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    total = 0
    residue = 1
    for y in range(b):
        total += residue == c
        if y + 1 < b:
            residue = residue * a % b
    return total


def sparse_exponents(b: int, k: int = K) -> tuple[int, ...]:
    if type(b) is not int or type(k) is not int or b < 2 or k < 2:
        raise ValueError("Требуется b >= 2 и k >= 2")
    return tuple(sorted({i * (b - 1) // (k - 1) for i in range(k)}))


def count_sp_naive(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    total = 0
    for y in sparse_exponents(b):
        residue = 1
        for _ in range(y):
            residue = residue * a % b
        total += residue == c
    return total


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    selected = set(sparse_exponents(b))
    total = 0
    residue = 1
    for y in range(b):
        if y in selected:
            total += residue == c
        if y + 1 < b:
            residue = residue * a % b
    return total


def binary_mod_power(a: int, y: int, b: int) -> tuple[int, int]:
    if type(y) is not int or y < 0 or b < 2:
        raise ValueError("Требуется y >= 0 и b >= 2")
    result = 1
    base = a % b
    multiplications = 0
    while y:
        if y & 1:
            result = result * base % b
            multiplications += 1
        y >>= 1
        if y:
            base = base * base % b
            multiplications += 1
    return result, multiplications


def residue_counts(a: int, b: int) -> tuple[int, ...]:
    validate(a, b, 0)
    counts = [0] * b
    residue = 1
    for y in range(b):
        counts[residue] += 1
        if y + 1 < b:
            residue = residue * a % b
    return tuple(counts)


def perturbations(p: tuple[int, int, int]):
    a, b, c = p
    validate(a, b, c)
    for step in (-1, 1):
        yield f"a{step:+d}", ((a + step) % b, b, c)
    for step in (-1, 1):
        if b + step >= 2:
            yield f"b{step:+d}", (a % (b + step), b + step, c % (b + step))
    for step in (-1, 1):
        yield f"c{step:+d}", (a, b, (c + step) % b)


def relative_input_change(p, q) -> Fraction:
    return max(Fraction(abs(v - u), max(abs(u), 1)) for u, v in zip(p, q))


def sensitivity(p, q, model=count_iter) -> Fraction:
    change = relative_input_change(p, q)
    if change == 0:
        raise ValueError("Нулевое возмущение")
    n = model(*p)
    return Fraction(abs(model(*q) - n), max(n, 1)) / change


def condition_details(p, model=count_iter):
    base = model(*p)
    rows = []
    for label, q in perturbations(p):
        change = relative_input_change(p, q)
        if change:
            value = model(*q)
            score = Fraction(abs(value - base), max(base, 1)) / change
            rows.append((label, q, value, score))
    return max((row[3] for row in rows), default=Fraction(0)), rows


def condition_number(a: int, b: int, c: int, model=count_iter) -> Fraction:
    return condition_details((a, b, c), model)[0]
