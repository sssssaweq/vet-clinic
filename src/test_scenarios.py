"""
Тестирование системы на контролируемых сценариях.

Идея: мы сами задаём признаки условной коровы, заранее знаем, какого результата
ожидаем, и проверяем, что обученные модели ведут себя именно так.

Три группы проверок:
  1. Сценарии: корова с высоким риском и корова с низким риском.
  2. Чувствительность: меняем один признак, остальные не трогаем, и смотрим,
     двигается ли риск в нужную сторону (хромота -> ламинит, зима -> копытная гниль).
  3. Целостность результатов: прогноз на 2026 год и приоритетный список без ошибок.

Запуск (после train_baseline.py, predict_2026.py и analytics_module.py):
    python src/test_scenarios.py
Результат также сохраняется в models/test_scenarios.csv.
"""

import json

import joblib
import pandas as pd

from train_baseline import DATA_DIR, FEATURES, MODELS_DIR, RISK_THRESHOLD

# ============================================================
# СЦЕНАРИИ
# ============================================================

# Признаки условных коров. Значения лежат в обычных границах данных.
HIGH_RISK_COW = {
    "age": 10, "lactation_number": 6, "milk_yield": 6500, "lameness_score": 5,
    "previous_examinations_count": 25, "diseases_last_6_months": 3,
    "has_chronic_disease": 1, "previous_sick": 1, "days_since_last_exam": 20,
    "is_winter_season": 1,
}
LOW_RISK_COW = {
    "age": 3, "lactation_number": 1, "milk_yield": 8000, "lameness_score": 0,
    "previous_examinations_count": 2, "diseases_last_6_months": 0,
    "has_chronic_disease": 0, "previous_sick": 0, "days_since_last_exam": 30,
    "is_winter_season": 0,
}


def load_models() -> tuple:
    """Общая модель и модели по болезням, обученные predict_2026.py."""
    overall_path = MODELS_DIR / "final_logreg.joblib"
    if not overall_path.exists():
        raise SystemExit("Нет обученных моделей. Сначала запусти predict_2026.py")

    with open(MODELS_DIR / "metrics_diseases.json", encoding="utf-8") as f:
        diseases = json.load(f)["diseases"]

    overall = joblib.load(overall_path)
    by_disease = {code: joblib.load(MODELS_DIR / f"final_disease_{code}.joblib") for code in diseases}
    return overall, by_disease, diseases


def risk(model, cow: dict) -> float:
    """Вероятность, которую выдаёт модель для одной коровы."""
    return float(model.predict_proba(pd.DataFrame([cow])[FEATURES])[:, 1][0])


def changed(cow: dict, **kwargs) -> dict:
    """Та же корова, но с изменёнными признаками."""
    return {**cow, **kwargs}


# ============================================================
# ПРОВЕРКИ
# ============================================================

def scenario_tests(overall, by_disease, diseases) -> list[dict]:
    results = []

    def add(group, name, expected, got, passed):
        results.append({"Группа": group, "Проверка": name, "Ожидаем": expected,
                        "Получили": got, "Результат": "пройден" if passed else "НЕ ПРОЙДЕН"})

    high = risk(overall, HIGH_RISK_COW)
    low = risk(overall, LOW_RISK_COW)
    add("Сценарии", "Корова с высоким риском: общий риск",
        f">= {RISK_THRESHOLD}", f"{high:.2f}", high >= RISK_THRESHOLD)
    add("Сценарии", "Корова с низким риском: общий риск",
        f"< {RISK_THRESHOLD}", f"{low:.2f}", low < RISK_THRESHOLD)
    add("Сценарии", "Риск высокой коровы больше, чем низкой",
        "больше", f"{high:.2f} > {low:.2f}", high > low)

    # Болезни с высоким риском у каждой из коров (порог своей болезни).
    def flagged(cow):
        return [d["name"] for code, d in diseases.items()
                if risk(by_disease[code], cow) >= d["threshold"]]

    flagged_high = flagged(HIGH_RISK_COW)
    flagged_low = flagged(LOW_RISK_COW)
    add("Сценарии", "Высокий риск: ламинит среди болезней с высоким риском",
        "есть", ", ".join(flagged_high) or "нет", "Ламинит" in flagged_high)
    add("Сценарии", "Низкий риск: болезней с высоким риском нет",
        "нет", ", ".join(flagged_low) or "нет", len(flagged_low) == 0)

    # Чувствительность: меняем один признак.
    base = LOW_RISK_COW
    lam_0 = risk(by_disease["laminitis"], changed(base, lameness_score=0))
    lam_4 = risk(by_disease["laminitis"], changed(base, lameness_score=4))
    add("Чувствительность", "Хромота 0 -> 4: риск ламинита растёт",
        "растёт", f"{lam_0:.2f} -> {lam_4:.2f}", lam_4 > lam_0)

    hoof_summer = risk(by_disease["hoof_rot"], changed(base, is_winter_season=0))
    hoof_winter = risk(by_disease["hoof_rot"], changed(base, is_winter_season=1))
    add("Чувствительность", "Лето -> зима: риск копытной гнили растёт",
        "растёт", f"{hoof_summer:.2f} -> {hoof_winter:.2f}", hoof_winter > hoof_summer)

    sick_no = risk(overall, changed(base, previous_sick=0, diseases_last_6_months=0))
    sick_yes = risk(overall, changed(base, previous_sick=1, diseases_last_6_months=3))
    add("Чувствительность", "Была болезнь недавно: общий риск растёт",
        "растёт", f"{sick_no:.2f} -> {sick_yes:.2f}", sick_yes > sick_no)

    young = risk(overall, changed(base, age=3))
    old = risk(overall, changed(base, age=10))
    add("Чувствительность", "Возраст 3 -> 10: общий риск растёт",
        "растёт", f"{young:.2f} -> {old:.2f}", old > young)

    return results


def integrity_tests() -> list[dict]:
    results = []

    def add(name, expected, got, passed):
        results.append({"Группа": "Целостность", "Проверка": name, "Ожидаем": expected,
                        "Получили": got, "Результат": "пройден" if passed else "НЕ ПРОЙДЕН"})

    forecast = pd.read_csv(DATA_DIR / "predictions_2026.csv", encoding="utf-8-sig", dtype={"number": str})
    animals = pd.read_csv(DATA_DIR / "animals.csv", encoding="utf-8-sig", dtype={"number": str})
    priority = pd.read_csv(DATA_DIR / "priority_list_2026.csv", encoding="utf-8-sig", dtype={"number": str})

    add("Прогноз есть для каждого животного", f"{len(animals)} строк", f"{len(forecast)} строк",
        len(forecast) == len(animals) and forecast["animal_id"].is_unique)

    risk_columns = [c for c in forecast.columns if c.startswith("risk_") and c != "risk_level"]
    inside = bool(((forecast[risk_columns] >= 0) & (forecast[risk_columns] <= 1)).all().all())
    add("Все вероятности в диапазоне 0..1", "да", "да" if inside else "нет", inside)

    add("В прогнозе нет пропусков", "0", str(int(forecast[risk_columns].isna().sum().sum())),
        forecast[risk_columns].isna().sum().sum() == 0)

    levels_ok = bool(((forecast["risk_probability"] >= RISK_THRESHOLD) == (forecast["risk_level"] == "Высокий")).all())
    add("Уровень риска согласован с порогом 0.6", "да", "да" if levels_ok else "нет", levels_ok)

    add("Приоритетный список: 40 коров без повторов", "40", str(len(priority)),
        len(priority) == 40 and priority["number"].is_unique)

    add("Все коровы списка есть в прогнозе", "да",
        "да" if set(priority["number"]) <= set(forecast["number"]) else "нет",
        set(priority["number"]) <= set(forecast["number"]))

    sorted_ok = bool(priority["excess"].is_monotonic_decreasing)
    add("Список отсортирован по убыванию превышения риска", "да", "да" if sorted_ok else "нет", sorted_ok)

    add("Номер коровы сохраняет ведущие нули (001)", "001", forecast["number"].min(),
        forecast["number"].min() == "001")

    return results


def main() -> None:
    overall, by_disease, diseases = load_models()
    results = scenario_tests(overall, by_disease, diseases) + integrity_tests()
    table = pd.DataFrame(results)

    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print(table.to_string(index=False))

    table.to_csv(MODELS_DIR / "test_scenarios.csv", index=False, encoding="utf-8-sig")

    failed = int((table["Результат"] != "пройден").sum())
    print(f"\nПройдено {len(table) - failed} из {len(table)}.")
    if failed:
        raise SystemExit("Есть непройденные проверки, смотрите таблицу выше.")


if __name__ == "__main__":
    main()
