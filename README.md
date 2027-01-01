# NBA First Basket Model

Sistema modular de probabilidades calibradas para el mercado **First Basket**.

## Enfoque
El evento se descompone por partido (`game_id`):
1. Probabilidad de ganar el salto inicial (`tip_win_prob`).
2. Probabilidad condicional de anotar el primer punto entre los 10 titulares (`softmax` por partido).

## Reglas anti-fuga (No Data Leakage)
- Toda variable *rolling* y rating Elo se calcula estrictamente con partidos anteriores (`shift(1)` / orden cronológico).
- Evaluación con validación temporal (*TimeSeriesSplit*) usando **Log-Loss**, **Brier Score**, **ECE** y **CLV / ROI**.
