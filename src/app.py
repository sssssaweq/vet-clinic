"""
Интерфейс ветеринара (Streamlit).

Что показывает приложение:
1. «Стадо» - таблица всех коров с общим риском, фильтры и поиск.
2. «Карточка коровы» - данные животного, риск по каждой болезни, история осмотров.
3. «Приоритетный список» - коровы, которых стоит осмотреть в первую очередь.
4. «Проверки и качество» - можно ли верить прогнозу (результаты аналитического модуля).

Приложение только читает готовые файлы. Перед первым запуском выполните по порядку:
    python src/generate.py
    python src/train_baseline.py
    python src/predict_2026.py
    python src/analytics_module.py

Запуск из корня репозитория:
    python -m streamlit run src/app.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# ============================================================
# НАСТРОЙКИ
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

HIGH = "Высокий"
RISK_THRESHOLD = 0.6      # порог высокого общего риска из ТЗ

PAGES = ["Стадо", "Карточка коровы", "Приоритетный список", "Проверки и качество"]

st.set_page_config(page_title="Vet Clinic: риск болезней", layout="wide")


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================

def require_files() -> None:
    """Если нужных файлов нет, объясняем, что запустить, и останавливаем приложение."""
    needed = [
        DATA_DIR / "animals.csv",
        DATA_DIR / "examinations.csv",
        DATA_DIR / "diagnoses.csv",
        DATA_DIR / "vets.csv",
        DATA_DIR / "predictions_2026.csv",
        DATA_DIR / "priority_list_2026.csv",
        DATA_DIR / "priority_by_disease_2026.csv",
        MODELS_DIR / "metrics_diseases.json",
        MODELS_DIR / "analytics_checks.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        st.error(
            "Не найдены файлы: " + ", ".join(missing) + ". "
            "Запустите по порядку: python src/generate.py, python src/train_baseline.py, "
            "python src/predict_2026.py, python src/analytics_module.py"
        )
        st.stop()


@st.cache_data
def load_forecast() -> pd.DataFrame:
    """Прогноз на 2026 год (общий риск и риск по болезням для каждой коровы)."""
    return pd.read_csv(DATA_DIR / "predictions_2026.csv", encoding="utf-8-sig", dtype={"number": str})


@st.cache_data
def load_animals() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "animals.csv", encoding="utf-8-sig", dtype={"number": str})


@st.cache_data
def load_exams() -> pd.DataFrame:
    """Осмотры вместе с названием диагноза, группой болезни и ФИО ветеринара."""
    exams = pd.read_csv(DATA_DIR / "examinations.csv", encoding="utf-8-sig", parse_dates=["exam_date"])
    diagnoses = pd.read_csv(DATA_DIR / "diagnoses.csv", encoding="utf-8-sig")
    vets = pd.read_csv(DATA_DIR / "vets.csv", encoding="utf-8-sig")

    exams = exams.merge(
        diagnoses[["diagnosis_id", "name", "disease_group"]].rename(columns={"name": "diagnosis"}),
        on="diagnosis_id",
        how="left",
    )
    exams = exams.merge(vets[["vet_id", "full_name"]], on="vet_id", how="left")
    return exams.sort_values("exam_date")


@st.cache_data
def load_priority() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "priority_list_2026.csv", encoding="utf-8-sig", dtype={"number": str})


@st.cache_data
def load_by_disease() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "priority_by_disease_2026.csv", encoding="utf-8-sig", dtype={"number": str})


@st.cache_data
def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def disease_table(cow: pd.Series, metrics: dict, checks: dict) -> pd.DataFrame:
    """Таблица рисков одной коровы по всем болезням (кроме скрытых из-за плохого качества модели)."""
    rows = []
    for code, d in metrics["diseases"].items():
        status = checks["models"][code]["status"]
        if status == "скрыть":
            continue
        rows.append(
            {
                "Болезнь": d["name"],
                "Риск": float(cow[f"risk_{code}"]),
                "Порог высокого риска": d["threshold"],
                "Уровень": "🔴 Высокий" if cow[f"level_{code}"] == HIGH else "🟢 Не высокий",
                "Надёжность модели": status,
            }
        )
    return pd.DataFrame(rows).sort_values("Риск", ascending=False)


# ============================================================
# СТРАНИЦЫ
# ============================================================

def page_herd(forecast: pd.DataFrame, priority: pd.DataFrame) -> None:
    st.header("Стадо: прогноз риска на 2026 год")
    st.caption(
        "Общий риск - вероятность, что на осмотре будет выявлена какая-либо болезнь. "
        f"Порог высокого риска: {RISK_THRESHOLD}. Прогноз не ставит диагноз, решение принимает ветеринар."
    )

    high_count = int((forecast["risk_level"] == HIGH).sum())
    stale_count = int((forecast["days_since_last_exam"] > 90).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Коров", len(forecast))
    c2.metric("Высокий общий риск", f"{high_count} ({high_count / len(forecast):.0%})")
    c3.metric("В приоритетном списке", len(priority))
    c4.metric("Без осмотра больше 90 дней", stale_count)

    # Фильтры.
    f1, f2, f3 = st.columns(3)
    query = f1.text_input("Поиск по номеру или кличке")
    level = f2.selectbox("Общий риск", ["Все", "Только высокий", "Только не высокий"])
    sort_by = f3.selectbox("Сортировка", ["По риску (сначала высокий)", "По номеру"])

    table = forecast.copy()
    if query:
        q = query.strip().lower()
        table = table[
            table["number"].str.lower().str.contains(q) | table["nickname"].str.lower().str.contains(q)
        ]
    if level == "Только высокий":
        table = table[table["risk_level"] == HIGH]
    elif level == "Только не высокий":
        table = table[table["risk_level"] != HIGH]

    if sort_by == "По номеру":
        table = table.sort_values("number")
    else:
        table = table.sort_values("risk_probability", ascending=False)

    view = pd.DataFrame(
        {
            "Номер": table["number"],
            "Кличка": table["nickname"],
            "Возраст": table["age"],
            "Общий риск": table["risk_probability"],
            "Статус": table["risk_level"].map(lambda x: "🔴 Высокий" if x == HIGH else "🟢 Не высокий"),
            "Самая подозрительная болезнь": table["top_disease"],
            "Дней с последнего осмотра": table["days_since_last_exam"],
        }
    )

    st.write(f"Показано коров: {len(view)}")
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "Общий риск": st.column_config.ProgressColumn(
                "Общий риск", min_value=0.0, max_value=1.0, format="%.2f"
            ),
        },
    )


def plot_history(cow_exams: pd.DataFrame):
    """Удой и хромота коровы по времени; красные точки - осмотры с болезнью."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    sick = cow_exams[cow_exams["is_sick"] == 1]

    axes[0].plot(cow_exams["exam_date"], cow_exams["milk_yield"], color="#999999", linewidth=1.2)
    axes[0].scatter(sick["exam_date"], sick["milk_yield"], color="#c1442a", s=45, zorder=3, label="осмотр с болезнью")
    axes[0].set_ylabel("Удой, кг")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(cow_exams["exam_date"], cow_exams["lameness_score"], color="#999999", linewidth=1.2)
    axes[1].scatter(sick["exam_date"], sick["lameness_score"], color="#c1442a", s=45, zorder=3)
    axes[1].set_ylabel("Хромота, баллы")
    axes[1].set_xlabel("Дата осмотра")

    fig.tight_layout()
    return fig


def page_cow(forecast, animals, exams, priority, metrics, checks) -> None:
    st.header("Карточка коровы")

    # Список для выбора: «номер кличка», самые рискованные сверху нельзя - выбираем по номеру.
    ordered = forecast.sort_values("number")
    labels = {f"{r.number} {r.nickname}": r.animal_id for r in ordered.itertuples()}
    choice = st.selectbox("Корова", list(labels))
    animal_id = labels[choice]

    cow = forecast[forecast["animal_id"] == animal_id].iloc[0]
    info = animals[animals["animal_id"] == animal_id].iloc[0]
    cow_exams = exams[exams["animal_id"] == animal_id]

    st.subheader(f"{cow['nickname']} (№ {cow['number']})")
    st.caption(f"Порода: {info['breed']}. Дата рождения: {info['birth_date']}. Возраст на 01.01.2026: {cow['age']} лет.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Общий риск", f"{cow['risk_probability']:.0%}")
    c2.metric("Статус", "Высокий" if cow["risk_level"] == HIGH else "Не высокий")
    c3.metric("Последний осмотр", cow["last_exam_date"])
    c4.metric("Дней с осмотра", int(cow["days_since_last_exam"]))

    if cow["days_since_last_exam"] > 90:
        st.warning("Последний осмотр был давно, прогноз по этой корове менее надёжен.")

    # Оповещение из приоритетного списка.
    in_list = priority[priority["number"] == cow["number"]]
    if len(in_list):
        row = in_list.iloc[0]
        st.warning(f"{row['alert_text']}. Рекомендация: {row['recommendation']}.")

    st.subheader("Риск по болезням")
    risks = disease_table(cow, metrics, checks)
    st.dataframe(
        risks,
        hide_index=True,
        column_config={
            "Риск": st.column_config.ProgressColumn("Риск", min_value=0.0, max_value=1.0, format="%.2f"),
            "Порог высокого риска": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    hidden = [
        d["name"] for code, d in metrics["diseases"].items() if checks["models"][code]["status"] == "скрыть"
    ]
    if hidden:
        st.caption("Не показано из-за низкого качества модели: " + ", ".join(hidden) + ".")

    st.subheader("История осмотров")
    st.pyplot(plot_history(cow_exams))
    plt.close("all")

    history = pd.DataFrame(
        {
            "Дата": cow_exams["exam_date"].dt.date,
            "Ветеринар": cow_exams["full_name"],
            "Диагноз": cow_exams["diagnosis"],
            "Группа": cow_exams["disease_group"],
            "Возраст": cow_exams["age"],
            "Лактация": cow_exams["lactation_number"],
            "Удой, кг": cow_exams["milk_yield"],
            "Хромота": cow_exams["lameness_score"],
            "Лечение": cow_exams["treatment"],
        }
    ).sort_values("Дата", ascending=False)
    st.dataframe(history, hide_index=True)


def page_priority(priority: pd.DataFrame, by_disease: pd.DataFrame) -> None:
    st.header("Приоритетный список")
    st.write(
        "Если показывать тревоги по всем болезням, их получат почти все коровы, и ветеринар перестанет их читать. "
        "Поэтому система выбирает коров, у которых риск болезни сильнее всего выше обычной частоты этой болезни. "
        "Рекомендация подсказывает, что проверить, а решение принимает ветеринар."
    )

    st.subheader(f"Первоочередной осмотр: {len(priority)} коров (10 % стада)")
    view = pd.DataFrame(
        {
            "№": priority["priority"],
            "Номер": priority["number"],
            "Кличка": priority["nickname"],
            "Болезнь": priority["disease"],
            "Риск": priority["risk"],
            "Обычная частота": priority["base_rate"],
            "Рекомендация": priority["recommendation"],
        }
    )
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "Риск": st.column_config.ProgressColumn("Риск", min_value=0.0, max_value=1.0, format="%.2f"),
            "Обычная частота": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    st.subheader("По каждой болезни: три коровы с самым высоким риском")
    diseases = list(by_disease["disease"].unique())
    choice = st.selectbox("Болезнь", ["Все"] + diseases)
    part = by_disease if choice == "Все" else by_disease[by_disease["disease"] == choice]
    view2 = pd.DataFrame(
        {
            "Болезнь": part["disease"],
            "Номер": part["number"],
            "Кличка": part["nickname"],
            "Риск": part["risk"],
            "Обычная частота": part["base_rate"],
            "Надёжность модели": part["reliability"],
            "Рекомендация": part["recommendation"],
        }
    )
    st.dataframe(
        view2,
        hide_index=True,
        column_config={
            "Риск": st.column_config.ProgressColumn("Риск", min_value=0.0, max_value=1.0, format="%.2f"),
            "Обычная частота": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    image = MODELS_DIR / "analytics_priority.png"
    if image.exists():
        st.image(str(image), caption="Самые рискованные коровы по болезням против обычной частоты")


def page_checks(metrics: dict, checks: dict) -> None:
    st.header("Проверки и качество: можно ли верить прогнозу")
    st.caption("Результаты аналитического модуля (python src/analytics_module.py).")

    data = checks["data"]
    st.subheader("1. Качество данных")
    c1, c2, c3 = st.columns(3)
    c1.metric("Пропущенных значений", data["missing_values"])
    c2.metric("Значений вне границ", sum(data["out_of_range"].values()))
    c3.metric(f"Без осмотра больше {data['stale_limit_days']} дней", data["stale_animals"])

    drift = pd.DataFrame(
        [
            {
                "Признак": name,
                f"Среднее {data['years'][0]}": d["first_year_mean"],
                f"Среднее {data['years'][1]}": d["last_year_mean"],
                "Сдвиг (ст. откл.)": d["shift_in_std"],
                "Статус": "тревога" if d["alarm"] else "норма",
            }
            for name, d in data["drift"].items()
        ]
    )
    st.write("Дрейф признаков (порог тревоги: сдвиг больше 0.5 стандартного отклонения):")
    st.dataframe(drift, hide_index=True)

    st.subheader("2. Качество моделей по болезням")
    models = pd.DataFrame(
        [
            {
                "Болезнь": d["name"],
                "Случаев в данных": d["cases"]["train"] + d["cases"]["validation"] + d["cases"]["test"],
                "ROC-AUC (тест)": checks["models"][code]["test_auc"],
                "Порог высокого риска": d["threshold"],
                "Статус": checks["models"][code]["status"],
            }
            for code, d in metrics["diseases"].items()
        ]
    ).sort_values("ROC-AUC (тест)", ascending=False)
    st.write("Ниже 0.60 риск не показывается, ниже 0.70 показывается с пометкой «низкая надёжность».")
    st.dataframe(models, hide_index=True)

    st.subheader("3. Нагрузка оповещений")
    load = checks["alert_load"]
    c1, c2 = st.columns(2)
    c1.metric("Коров с хотя бы одной тревогой по порогам", f"{load['share_of_animals_with_any_alert']:.0%}")
    c2.metric("Размер приоритетного списка", load["priority_list_size"])
    if load["share_of_animals_with_any_alert"] > load["limit"]:
        st.warning(
            f"Тревогу получило бы больше {load['limit']:.0%} коров, поэтому ветеринару показывается "
            "только приоритетный список."
        )

    st.subheader("Графики модели")
    for file_name, caption in [
        ("roc_diseases.png", "ROC-кривые общей модели и моделей по болезням"),
        ("feature_effects_heatmap.png", "Влияние признаков на риск болезней"),
        ("dynamics_milk_by_disease.png", "Как меняется удой после болезни"),
    ]:
        path = MODELS_DIR / file_name
        if path.exists():
            st.image(str(path), caption=caption)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    require_files()

    forecast = load_forecast()
    animals = load_animals()
    exams = load_exams()
    priority = load_priority()
    by_disease = load_by_disease()
    metrics = load_json(str(MODELS_DIR / "metrics_diseases.json"))
    checks = load_json(str(MODELS_DIR / "analytics_checks.json"))

    st.sidebar.title("Vet Clinic")
    page = st.sidebar.radio("Раздел", PAGES)
    st.sidebar.caption(
        "Прогноз на 01.01.2026 по истории осмотров. Данные синтетические. "
        "Система помогает выбрать коров для осмотра и не ставит диагноз."
    )

    if page == "Стадо":
        page_herd(forecast, priority)
    elif page == "Карточка коровы":
        page_cow(forecast, animals, exams, priority, metrics, checks)
    elif page == "Приоритетный список":
        page_priority(priority, by_disease)
    else:
        page_checks(metrics, checks)


main()
