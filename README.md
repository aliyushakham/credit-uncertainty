# credit-uncertainty


> Uncertainty-aware credit scoring: модель которая знает когда она не уверена.

## Идея

Обычный кредитный скоринг даёт бинарный ответ — одобрить или отказать.
Но у модели есть зона неопределённости где любое автоматическое решение ненадёжно.

Этот проект строит **трёхзонную систему решений**:
- ✅ **APPROVE** — низкий риск, одобряем автоматически
- ⚠️ **REVIEW** — неопределённость высокая, отправляем аналитику
- ❌ **REJECT** — высокий риск, отказываем автоматически

Пороги между зонами оптимизируются через **бизнес-стоимость ошибок**,
а не через accuracy.

## Что внутри

- Сравнение 5 моделей: LogReg, RandomForest, XGBoost, LightGBM, CatBoost
- Калибровка вероятностей (Platt Scaling, Isotonic Regression)
- SHAP-объяснения для каждой заявки
- Банковские метрики: KS-статистика, Lift curve, PSI
- Оптимизация порогов через бизнес-функцию стоимости
- Streamlit-приложение с тремя вкладками

## Датасет

Give Me Some Credit (Kaggle) — 150k заявок, 6.7% дефолтов.

Скачай `cs-training.csv` и положи в `data/raw/`.

## Запуск

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Прогони ноутбуки 01→05 по порядку
.venv/bin/python -m streamlit run app/streamlit_app.py
```

## Стек
Python · scikit-learn · XGBoost · LightGBM · CatBoost · SHAP · Streamlit · Plotly