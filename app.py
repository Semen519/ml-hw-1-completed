from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Стоимость автомобиля", layout="wide")
st.title("Оценка стоимости автомобиля")

@st.cache_resource
def load_model():
    with Path(__file__).with_name("car_price_model.pickle").open("rb") as file:
        return pickle.load(file)

def prepare(data):
    missing = set(artifact["columns"]) - set(data.columns)
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(sorted(missing)))
    data = data[artifact["columns"]].copy()
    for column in ["mileage", "engine", "max_power"]:
        data[column] = data[column].astype("string").str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    for column in artifact["medians"].index:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.fillna(artifact["medians"])
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    return data

artifact = load_model()
data = artifact["eda_data"]
predict_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with predict_tab:
    st.write("Загрузите CSV. Прогноз цены — в индийских рупиях.")
    st.write("Столбцы: " + ", ".join(artifact["columns"]))
    uploaded = st.file_uploader("CSV-файл", type="csv")
    if uploaded is not None:
        try:
            source = pd.read_csv(uploaded)
            if source.empty:
                raise ValueError("Файл не содержит строк")
            predictions = artifact["pipeline"].predict(prepare(source))
            st.dataframe(source.assign(predicted_price=predictions))
            if (predictions < 0).any():
                st.warning("Получены отрицательные цены: проверьте признаки.")
        except (ValueError, TypeError, KeyError) as error:
            st.error(str(error))

with eda_tab:
    feature = st.selectbox("Распределение", ["selling_price", "year", "km_driven", "mileage", "engine", "max_power"])
    fig, ax = plt.subplots()
    ax.hist(data[feature], bins=40)
    ax.set(xlabel=feature, ylabel="Количество автомобилей")
    st.pyplot(fig)
    plt.close(fig)
    st.scatter_chart(data, x="max_power", y="selling_price")

with weights_tab:
    weights = pd.Series(artifact["pipeline"].named_steps["model"].coef_, index=artifact["feature_names"])
    st.bar_chart(weights.rename("Коэффициент"), horizontal=True)
    st.caption("Числовые признаки стандартизованы; коэффициенты категорий заданы относительно базовых категорий.")
