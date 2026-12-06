"""
Аналитический модуль: что ветеринар видит на выходе и как этим пользоваться.

Модель выдаёт много чисел: 13 рисков болезней для каждой из 400 коров. Если показать
всё сразу, ветеринар утонет в оповещениях. Этот скрипт превращает прогноз в
короткий понятный результат и проверяет, можно ли ему верить.

Что делает скрипт:
1. ПРОВЕРКА 1. Качество данных: нет ли пропусков и невозможных значений,
   не устарел ли последний осмотр коровы, не «уплыли» ли признаки со временем.
2. ПРОВЕРКА 2. Качество модели: по каким болезням модели можно верить
   (ROC-AUC на тесте), а по каким риск лучше не показывать.
3. ПРОВЕРКА 3. Скрытый показатель - нагрузка оповещений: какая доля коров
   получила тревогу. Если слишком много, ветеринар перестанет их читать.
4. Формирует приоритетный список коров на осмотр (с текстом оповещения
   и рекомендацией) и график.

Перед запуском нужно выполнить:
    python src/train_baseline.py
    python src/predict_2026.py

Запуск из корня репозитория:
    python src/analytics_module.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from train_baseline import DATA_DIR, MODELS_DIR, load_data

# ============================================================
# НАСТРОЙКИ (пороги тревоги)
# ============================================================

# Проверка 1: допустимые значения признаков.
VALID_RANGES = {
    "age": (1, 15),
    "lactation_number": (1, 10),
    "milk_yield": (3000, 15000),
    "lameness_score": (0, 5),
}
STALE_DAYS = 90          # осмотр старше стольких дней: прогноз ненадёжен
DRIFT_LIMIT = 0.5        # сдвиг среднего признака между первым и последним годом (в стандартных отклонениях)

# Проверка 2: качество модели болезни по ROC-AUC на тесте.
AUC_HIDE = 0.60          # ниже: риск этой болезни не показываем
AUC_WARN = 0.70          # ниже: показываем с пометкой «низкая надёжность»

# Проверка 3: нагрузка оповещений.
ALERT_SHARE_LIMIT = 0.30   # если тревогу получили больше коров, это слишком много
PRIORITY_SHARE = 0.10      # в приоритетный список берём столько коров (10 % стада)
TOP_PER_DISEASE = 3        # сколько коров показываем отдельно по каждой болезни

# Что рекомендуется проверить при повышенном риске болезни (решение принимает ветеринар).
RECOMMENDATIONS = {
    "Ламинит": "осмотреть копыта, оценить хромоту",
    "Некробактериоз": "осмотреть копыта и конечности, оценить хромоту",
    "Копытная гниль": "осмотреть копыта, проверить условия содержания",
    "Мастит": "осмотреть вымя, проверить молоко",
    "Эндометрит": "провести акушерско-гинекологический осмотр",
    "Кетоз": "проверить рацион и обмен веществ",
    "Ацидоз рубца": "проверить рацион и обмен веществ",
    "Гипокальциемия": "проверить рацион и обмен веществ (кальций)",
    "Авитаминоз": "проверить рацион и обеспеченность витаминами",
    "Бронхопневмония": "осмотреть органы дыхания, проверить условия содержания",
    "Отит": "осмотреть уши, проверить условия содержания",
    "Паратуберкулез": "направить на лабораторное обследование",
    "Лейкоз": "направить на лабораторное обследование",
}


# ============================================================
# ПРОВЕРКИ
# ============================================================

def check_data(exams: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    """Проверка 1: качество данных."""
    missing = int(exams.isna().sum().sum())

    out_of_range = {}
    for column, (low, high) in VALID_RANGES.items():
        out_of_range[column] = int(((exams[column] < low) | (exams[column] > high)).sum())

    stale = forecast[forecast["days_since_last_exam"] > STALE_DAYS]

    # Дрейф: насколько среднее значение признака в последнем году отличается от первого.
    exams = exams.assign(year=exams["exam_date"].dt.year)
    first, last = exams["year"].min(), exams["year"].max()
    drift = {}
    # Возраст и номер лактации не проверяем: у одних и тех же коров они растут сами.
    for column in ["milk_yield", "lameness_score"]:
        a = exams.loc[exams["year"] == first, column]
        b = exams.loc[exams["year"] == last, column]
        shift = (b.mean() - a.mean()) / a.std()
        drift[column] = {
            "first_year_mean": round(float(a.mean()), 2),
            "last_year_mean": round(float(b.mean()), 2),
            "shift_in_std": round(float(shift), 2),
            "alarm": bool(abs(shift) > DRIFT_LIMIT),
        }

    return {
        "missing_values": missing,
        "out_of_range": out_of_range,
        "stale_animals": int(len(stale)),
        "stale_limit_days": STALE_DAYS,
        "drift": drift,
        "years": [int(first), int(last)],
    }


def check_models(metrics: dict) -> dict:
    """Проверка 2: качество модели по каждой болезни."""
    result = {}
    for code, d in metrics["diseases"].items():
        auc = d["metrics"]["test"]["roc_auc"]
        if auc < AUC_HIDE:
            status = "скрыть"
        elif auc < AUC_WARN:
            status = "низкая надёжность"
        else:
            status = "надёжно"
        result[code] = {"name": d["name"], "test_auc": round(auc, 3), "status": status}
    return result


# ============================================================
# ПРИОРИТЕТНЫЙ СПИСОК
# ============================================================

def build_priority_list(forecast, exams, models_check) -> tuple[pd.DataFrame, float]:
    """
    Для каждой коровы находит болезнь, риск которой сильнее всего выше обычной частоты
    (excess = риск минус частота болезни в данных, в долях) и берёт PRIORITY_SHARE
    самых заметных коров. Так наверх попадают не редкие болезни с малым риском,
    а коровы, у которых вероятность болезни реально высокая.
    Болезни со статусом «скрыть» в списке не участвуют.
    Возвращает таблицу приоритетов и долю коров, получивших хотя бы одну тревогу
    по порогам болезней (для проверки 3).
    """
    frequency = exams["disease"].value_counts(normalize=True)

    rows = []
    alerted = 0
    for _, cow in forecast.iterrows():
        best = None
        any_alert = False
        for code, info in models_check.items():
            if info["status"] == "скрыть":
                continue
            if cow[f"level_{code}"] == "Высокий":
                any_alert = True
            excess = cow[f"risk_{code}"] - frequency[info["name"]]
            if best is None or excess > best["excess"]:
                best = {
                    "code": code,
                    "disease": info["name"],
                    "risk": float(cow[f"risk_{code}"]),
                    "base_rate": float(frequency[info["name"]]),
                    "excess": float(excess),
                    "lift": float(cow[f"risk_{code}"] / frequency[info["name"]]),
                    "reliability": info["status"],
                }
        alerted += any_alert
        rows.append(
            {
                "animal_id": int(cow["animal_id"]),
                "nickname": cow["nickname"],
                "number": cow["number"],
                "overall_risk": float(cow["risk_probability"]),
                **best,
            }
        )

    table = pd.DataFrame(rows).sort_values("excess", ascending=False).reset_index(drop=True)
    size = round(len(table) * PRIORITY_SHARE)
    table = table.head(size).copy()
    table.insert(0, "priority", range(1, len(table) + 1))

    table["alert_text"] = table.apply(
        lambda r: (
            f"Корова {r['number']} ({r['nickname']}): повышенный риск болезни «{r['disease']}» "
            f"(риск {r['risk']:.0%} при обычной частоте {r['base_rate']:.0%}, выше в {r['lift']:.1f} раза)"
        ),
        axis=1,
    )
    table["recommendation"] = table["disease"].map(RECOMMENDATIONS)
    table = table.drop(columns=["code"])
    return table, alerted / len(forecast)


def build_top_by_disease(forecast, exams, models_check) -> pd.DataFrame:
    """По каждой болезни (кроме скрытых) - коровы с самым высоким риском именно этой болезни."""
    frequency = exams["disease"].value_counts(normalize=True)

    rows = []
    for code, info in models_check.items():
        if info["status"] == "скрыть":
            continue
        top = forecast.nlargest(TOP_PER_DISEASE, f"risk_{code}")
        for rank, cow in enumerate(top.itertuples(), start=1):
            rows.append(
                {
                    "disease": info["name"],
                    "rank": rank,
                    "number": cow.number,
                    "nickname": cow.nickname,
                    "risk": float(getattr(cow, f"risk_{code}")),
                    "base_rate": float(frequency[info["name"]]),
                    "reliability": info["status"],
                    "recommendation": RECOMMENDATIONS[info["name"]],
                }
            )
    return pd.DataFrame(rows)


def save_plot(by_disease: pd.DataFrame) -> None:
    """График: у кого из коров риск каждой болезни самый высокий и как он соотносится с обычной частотой."""
    diseases = list(by_disease["disease"].unique())[::-1]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for i, disease in enumerate(diseases):
        part = by_disease[by_disease["disease"] == disease]
        ax.scatter(part["risk"] * 100, [i] * len(part), color="#c1442a", s=70, zorder=3,
                   label="три коровы с наибольшим риском" if i == 0 else None)
        ax.scatter(part["base_rate"].iloc[0] * 100, i, color="#1c2024", marker="|", s=400, zorder=3,
                   label="обычная частота болезни" if i == 0 else None)
        ax.axhline(i, color="#dddddd", linewidth=0.8, zorder=1)

    labels = []
    for disease in diseases:
        reliability = by_disease.loc[by_disease["disease"] == disease, "reliability"].iloc[0]
        labels.append(disease + (" (низкая надёжность)" if reliability != "надёжно" else ""))
    ax.set_yticks(range(len(diseases)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Вероятность болезни, %")
    ax.set_title("Риск по болезням: самые рискованные коровы против обычной частоты")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "analytics_priority.png", dpi=130)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    forecast = pd.read_csv(DATA_DIR / "predictions_2026.csv", encoding="utf-8-sig", dtype={"number": str})
    exams = load_data()
    with open(MODELS_DIR / "metrics_diseases.json", encoding="utf-8") as f:
        metrics = json.load(f)

    print("=" * 74)
    print("АНАЛИТИЧЕСКИЙ МОДУЛЬ: ПРОВЕРКИ И ПРИОРИТЕТНЫЙ СПИСОК НА 2026 ГОД")
    print("=" * 74)

    # ----- Проверка 1 -----
    data_check = check_data(exams, forecast)
    bad_ranges = {k: v for k, v in data_check["out_of_range"].items() if v}
    print("\nПРОВЕРКА 1. КАЧЕСТВО ДАННЫХ")
    print(f"  Пропущенных значений: {data_check['missing_values']}  (тревога: больше 0)")
    print(f"  Значений вне допустимых границ: {sum(data_check['out_of_range'].values())}"
          f"{'  ' + str(bad_ranges) if bad_ranges else ''}  (тревога: больше 0)")
    print(f"  Коров без осмотра дольше {STALE_DAYS} дней на дату прогноза: "
          f"{data_check['stale_animals']} из {len(forecast)}  (прогноз по ним менее надёжен)")
    print(f"  Дрейф признаков {data_check['years'][0]} -> {data_check['years'][1]} "
          f"(тревога: сдвиг больше {DRIFT_LIMIT} ст. откл.):")
    for column, d in data_check["drift"].items():
        mark = "ТРЕВОГА" if d["alarm"] else "норма"
        print(f"    {column:<18} {d['first_year_mean']:>8} -> {d['last_year_mean']:>8}  "
              f"сдвиг {d['shift_in_std']:+.2f}  {mark}")

    # ----- Проверка 2 -----
    models_check = check_models(metrics)
    print("\nПРОВЕРКА 2. КАЧЕСТВО МОДЕЛЕЙ (ROC-AUC на тесте)")
    print(f"  Порог: ниже {AUC_HIDE} - риск не показываем; ниже {AUC_WARN} - с пометкой")
    for info in sorted(models_check.values(), key=lambda i: -i["test_auc"]):
        print(f"  {info['name']:<18} {info['test_auc']:.3f}  {info['status']}")

    # ----- Приоритетный список и проверка 3 -----
    table, alert_share = build_priority_list(forecast, exams, models_check)
    print("\nПРОВЕРКА 3. НАГРУЗКА ОПОВЕЩЕНИЙ (скрытый показатель)")
    print(f"  Получили бы хотя бы одну тревогу по порогам болезней: {alert_share:.0%} коров "
          f"(тревога: больше {ALERT_SHARE_LIMIT:.0%})")
    if alert_share > ALERT_SHARE_LIMIT:
        print(f"  ТРЕВОГА: слишком много. Поэтому ветеринару показываем только приоритетный список: "
              f"{len(table)} коров ({PRIORITY_SHARE:.0%} стада)")

    print("\nПРИОРИТЕТНЫЙ СПИСОК (первые 10):")
    for r in table.head(10).itertuples():
        print(f"  {r.priority:>2}. {r.alert_text}")
        print(f"      Рекомендация: {r.recommendation}. Надёжность модели: {r.reliability}")

    by_disease = build_top_by_disease(forecast, exams, models_check)
    print("\nПО КАЖДОЙ БОЛЕЗНИ: ТРИ КОРОВЫ С САМЫМ ВЫСОКИМ РИСКОМ")
    for disease, group in by_disease.groupby("disease", sort=False):
        cows = ", ".join(f"{r.number} {r.nickname} ({r.risk:.0%})" for r in group.itertuples())
        print(f"  {disease:<16} {cows}   [{group['reliability'].iloc[0]}]")

    # ----- Сохранение -----
    by_disease.to_csv(DATA_DIR / "priority_by_disease_2026.csv", index=False, encoding="utf-8-sig")
    table.to_csv(DATA_DIR / "priority_list_2026.csv", index=False, encoding="utf-8-sig")
    checks = {
        "data": data_check,
        "models": models_check,
        "alert_load": {
            "share_of_animals_with_any_alert": round(alert_share, 3),
            "limit": ALERT_SHARE_LIMIT,
            "priority_list_size": int(len(table)),
        },
    }
    with open(MODELS_DIR / "analytics_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    save_plot(by_disease)

    print("\nСохранено: data/priority_list_2026.csv, data/priority_by_disease_2026.csv, "
          "models/analytics_checks.json, models/analytics_priority.png")


if __name__ == "__main__":
    main()
