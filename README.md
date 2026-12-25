# Численные методы · лабораторные работы 1, 2 и 3

[Отчёт по работам 1 и 2](report.pdf) · [Отчёт по работе 3](lab3/report.pdf)

| Работа | Исходный код | Результаты экспериментов |
| --- | --- | --- |
| 1. Чувствительность и число обусловленности | [Модель](lab1/model.py), [эксперименты](lab1/run_experiments.py) | [Таблицы](lab1/results), [графики](lab1/figures), [приложение](lab1/APPENDIX.md) |
| 2. Поиск минимума без производной | [Методы](lab2/methods.py), [эксперименты](lab2/experiments.py) | [Таблицы и истории](lab2/results), [графики](lab2/plots) |
| 3. Основы статистики и визуализации данных | [Расчёты](lab3/analysis.py), [эксперименты](lab3/experiments.py) | [Данные](lab3/data), [таблицы](lab3/results), [PNG и HTML](lab3/plots) |

Нужен Python 3.10 или новее. В первых двух работах используется только стандартная библиотека. Команды запускаются из корня репозитория.

```text
python lab1/verify.py
python lab2/verify.py
python lab1/run_experiments.py
python lab2/experiments.py
```

В первой работе время измеряется на текущем компьютере. Случаи с прогнозом более 60 секунд помечены в таблице как «не выполнять». Во второй работе повторный запуск дополнительно создаёт CSV всех вычисленных точек в `lab2/results/samples/`.

В [третьей работе](lab3) используются NumPy, pandas, scikit-learn, Matplotlib и Plotly. Все три интерактивных графика можно открыть без интернета после загрузки файлов HTML.

```text
python -m pip install -r lab3/requirements.txt
python lab3/experiments.py
python lab3/verify.py
```
