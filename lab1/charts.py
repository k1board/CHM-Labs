import html
import math
from pathlib import Path


COLORS = ("#24559b", "#db6b26", "#2a8a60", "#a3499d")


def line_chart(path, title, series, xlabel, ylabel, logx=False, logy=False):
    width, height = 1000, 620
    left, right, top, bottom = 100, 35, 80, 100
    points = [(x, y) for _, values in series for x, y in values if (not logx or x > 0) and (not logy or y > 0)]
    transform_x = math.log10 if logx else lambda x: x
    transform_y = math.log10 if logy else lambda y: y
    xmin, xmax = min(transform_x(x) for x, _ in points), max(transform_x(x) for x, _ in points)
    ymin, ymax = min(transform_y(y) for _, y in points), max(transform_y(y) for _, y in points)
    if xmin == xmax:
        xmax += 1
    if ymin == ymax:
        ymax += 1
    margin = (ymax - ymin) * 0.08
    ymin, ymax = ymin - margin, ymax + margin
    px = lambda x: left + (transform_x(x) - xmin) / (xmax - xmin) * (width - left - right)
    py = lambda y: height - bottom - (transform_y(y) - ymin) / (ymax - ymin) * (height - top - bottom)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Segoe UI,Arial,sans-serif" fill="#203047" font-size="15">', f'<text x="{left}" y="32" font-size="23" font-weight="600">{html.escape(title)}</text>']
    for i in range(6):
        tx = xmin + (xmax - xmin) * i / 5
        ty = ymin + (ymax - ymin) * i / 5
        xval = 10**tx if logx else tx
        yval = 10**ty if logy else ty
        x = px(xval)
        y = py(yval)
        elements.extend([f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height-bottom}" stroke="#e5e9ef"/>', f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e9ef"/>', f'<text x="{x:.2f}" y="{height-bottom+27}" text-anchor="middle">{xval:.3g}</text>', f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end">{yval:.3g}</text>'])
    elements.extend([f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#203047"/>', f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#203047"/>', f'<text x="{(left+width-right)/2}" y="{height-28}" text-anchor="middle">{html.escape(xlabel)}</text>', f'<text transform="translate(24 {(top+height-bottom)/2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>'])
    for index, (name, values) in enumerate(series):
        values = [(x, y) for x, y in values if (not logx or x > 0) and (not logy or y > 0)]
        color = COLORS[index % len(COLORS)]
        coords = ' '.join(f'{px(x):.2f},{py(y):.2f}' for x, y in values)
        elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        elements.extend(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="3.4" fill="{color}"/>' for x, y in values)
        legend_x = left + index * 270
        elements.extend([f'<line x1="{legend_x}" y1="55" x2="{legend_x+28}" y2="55" stroke="{color}" stroke-width="3"/>', f'<text x="{legend_x+36}" y="60">{html.escape(name)}</text>'])
    elements.append('</g></svg>')
    Path(path).write_text('\n'.join(elements), encoding='utf-8')


def histogram(path, frequencies):
    width, height = 1000, 620
    left, right, top, bottom = 90, 30, 70, 90
    bins = max(frequencies) + 1
    maximum = max(frequencies.values())
    plot_width, plot_height = width - left - right, height - top - bottom
    scale = math.log10(maximum + 1)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Segoe UI,Arial,sans-serif" fill="#203047" font-size="15">', f'<text x="{left}" y="32" font-size="23" font-weight="600">Распределение N при 2 ≤ b ≤ 50</text>']
    for value in (0, 1, 10, 100, 1000, 10000):
        y = height - bottom - math.log10(value + 1) / scale * plot_height
        elements.extend([f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e9ef"/>', f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end">{value}</text>'])
    for n in range(bins):
        count = frequencies.get(n, 0)
        x = left + n / bins * plot_width
        bar_height = math.log10(count + 1) / scale * plot_height
        elements.append(f'<rect x="{x+1:.2f}" y="{height-bottom-bar_height:.2f}" width="{plot_width/bins-2:.2f}" height="{bar_height:.2f}" fill="#24559b"><title>N={n}: {count} точек</title></rect>')
        if n % 5 == 0:
            elements.append(f'<text x="{x+plot_width/bins/2:.2f}" y="{height-bottom+25}" text-anchor="middle">{n}</text>')
    elements.extend([f'<text x="{left}" y="{height-28}">N (ось частоты: log10(число точек + 1))</text>', '</g></svg>'])
    Path(path).write_text('\n'.join(elements), encoding='utf-8')
