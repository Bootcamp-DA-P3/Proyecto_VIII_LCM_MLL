import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------
# 0. CONFIGURACIÓN DE LA PÁGINA Y ESTILOS
# ---------------------------------------------------------
st.set_page_config(
    page_title="EDA - Violencia Sexual", page_icon="📊", layout="wide")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

st.title("EDA - Análisis Exploratorio de Datos")
st.markdown("""
En este estudio vas a poder:
- Explorar y entender los datos recogidos sobre violencia a las mujeres.
- Revisar la limpieza y preparación de los datos.
- Visualizar distribuciones para encontrar patrones.
""")

st.divider()

# ---------------------------------------------------------
# 1. CARGA Y LIMPIEZA DE DATOS (CON CACHÉ)
# ---------------------------------------------------------

# Recuperamos el DataFrame cargado en app.py
#  df = st.session_state["df"]

# df.to_parquet("../Data_tmp/df_EDA.parquet")


st.sidebar.header("📥 Nuevo Dataset")
uploaded_file = st.sidebar.file_uploader("Sube tu archivo CSV (separado por ';')", type=["csv"])


st.sidebar.header("📥 Paso 1: Carga de datos")
uploaded_file = st.sidebar.file_uploader("Sube tu archivo CSV (separado por ';')", type=["csv"])
ruta_defecto = "../Data/data_2025.csv"

@st.cache_data
def cargar_y_limpiar_datos(fuente):
    df_raw = pd.read_csv(fuente, sep=";", encoding="utf-8")
    df = df_raw.copy()
            
    return df_raw, df

try:
    if uploaded_file is not None:
        df_raw, df = cargar_y_limpiar_datos(uploaded_file)
    else:
        df_raw, df = cargar_y_limpiar_datos(ruta_defecto)
except FileNotFoundError:
    st.warning(f"⚠️ No se encontró el archivo por defecto. Por favor, sube el archivo desde el panel lateral.")
    st.stop()
except Exception as e:
    st.error(f"Error al cargar los datos: {e}")
    st.stop()




@st.cache_data
def cargar_y_limpiar_datos(fuente):
    df_raw = pd.read_csv(fuente, sep=";", encoding="utf-8")
    # df_raw.to_parquet("../Data_tmp/df_pre.parquet")
    df = df_raw.copy()

    return df_raw, df

try:
    if uploaded_file is not None:
        df_raw, df = cargar_y_limpiar_datos(uploaded_file)
    else:
        df = pd.read_parquet("../Data_tmp/df_EDA.parquet")
        df_raw = df #pd.read_parquet("../Data_tmp/df_pre.parquet")
except FileNotFoundError:
    st.warning(f"⚠️ No se encontró el archivo por defecto. Por favor, sube el archivo desde el panel lateral.")
    st.stop()
except Exception as e:
    st.error(f"Error al cargar los datos: {e}")
    st.stop()


# ---------------------------------------------------------
# SECCIÓN 1: EXPLORACIÓN INICIAL
# ---------------------------------------------------------
st.header("1. Primera Exploración del Dataset")

col1, col2 = st.columns(2)
col1.metric("Total de Filas", f"{df.shape[0]:,}")
col2.metric("Total de Columnas (limpias)", df.shape[1])

st.subheader("Primeras filas (`df.head()`)")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Columnas disponibles")
st.write(df.columns.tolist())

st.subheader("Tipos de datos y valores no nulos")
info_df = pd.DataFrame({
    "Columna": df.columns,
    "Tipo de Dato": df.dtypes.astype(str),
    "Valores No Nulos": df.notnull().sum().values,
    "Valores Nulos": df.isnull().sum().values
})
st.dataframe(info_df, use_container_width=True, hide_index=True)

st.divider()