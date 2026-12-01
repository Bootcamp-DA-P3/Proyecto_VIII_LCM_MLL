import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Proyecto VIII", layout="wide")

RUTA_PARQUET = Path("Data_tmp/df_EDA.parquet")
RUTA_PRE = Path("Data_tmp/df_pre.parquet")

# Cargamos el .parquet para todas las pestañas
@st.cache_data
def cargar_datos(ruta: Path) -> pd.DataFrame:
    return pd.read_parquet(ruta)

if not RUTA_PARQUET.exists():
    st.error(f"No se encontró el archivo: {RUTA_PARQUET}")
    st.stop()

if "df" not in st.session_state:
    st.session_state["df"] = cargar_datos(RUTA_PARQUET)

# --- Navegación ---
# Definir cada archivo .py como una página
p_inicio = st.Page("pages/home.py", title="Inicio", icon=":material/home:", default=True)
p_eda = st.Page("pages/EDA.py", title="Estudio EDA", icon=":material/analytics:")
p_regre = st.Page("pages/regressions.py", title="Regresión", icon=":material/analytics:")
p_predi = st.Page("pages/predi.py", title="Predicción", icon=":material/analytics:")
p_clasifi = st.Page("pages/classification.py", title="Clasificación", icon=":material/analytics:")
p_config = st.Page("pages/config.py", title="Configuración", icon=":material/analytics:")

# Navegación superior ("top") o lateral ("sidebar")
pg = st.navigation(
    [p_inicio, p_eda, p_regre, p_predi, p_clasifi, p_config],
    position="top",  # o "sidebar"
)

# Cualquier elemento común (logo, filtros globales, usuario) va aquí
st.sidebar.caption("Usuario conectado: Admin")


# Opcional: botón para forzar recarga si actualizas el .parquet
with st.sidebar:
    if st.button("Recargar datos"):
        cargar_datos.clear()
        st.session_state["df"] = cargar_datos(RUTA_PARQUET)
        st.rerun()

# Ejecuta la página seleccionada
pg.run()