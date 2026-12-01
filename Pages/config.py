STREAMLIT EDA VIEJO


import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import io

# ==========================================
# Configuración de la página
# ==========================================
st.set_page_config(
    page_title="Violencia sexual - EDA",
    page_icon="📊",
    layout="wide"
)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

st.title("📊 Violencia sexual - EDA - Análisis Exploratorio de Datos")
st.markdown("""
En esta aplicación interactiva puedes:
- Explorar y entender los datos recogidos sobre violencia a las mujeres.
- Limpiar y preparar los datos.
- Crear visualizaciones para encontrar patrones.
- Responder preguntas que se generen.
""")

# ==========================================
# Paso 1: Carga de datos
# ==========================================
st.sidebar.header("📥 Paso 1: Carga de datos")
uploaded_file = st.sidebar.file_uploader("Sube tu archivo CSV (separado por ';')", type=["csv"])
ruta_defecto = "../Data/data_2025.csv"

@st.cache_data
def cargar_y_limpiar_datos(fuente):
    df_raw = pd.read_csv(fuente, sep=";", encoding="utf-8")
    df = df_raw.copy()
    
    # Paso 4.3: Eliminar columnas irrelevantes
    columnas_a_borrar = ['cs_sexo', 'dt_nasc']
    cols_existentes = [c for c in columnas_a_borrar if c in df.columns]
    if cols_existentes:
        df = df.drop(columns=cols_existentes)
        
    # Paso 4.4: Limpieza de edad y fechas
    if "nu_idade_n" in df.columns:
        df["idae"] = pd.to_numeric(df["nu_idade_n"].astype(str).str.replace(",", "."), errors="coerce")
    if "dt_notific" in df.columns:
        df["dt_notific"] = pd.to_datetime(df["dt_notific"], errors="coerce")
        df["mes_noti"] = df["dt_notific"].dt.month
        
    # Agrupación de municipios (Top 10 + 'Outros')
    if "id_mn_resi" in df.columns:
        top_municipios = df["id_mn_resi"].value_counts().nlargest(10).index
        df["mun_gr"] = np.where(df["id_mn_resi"].isin(top_municipios), df["id_mn_resi"], "Outros")
        
    # Paso 5: Renombrar Columnas
    renombres = {
        'dt_notific': 'Fecha_notificacion',
        'nu_idade_n': 'Edad',
        'cs_raca': 'Raza',
        'id_mn_resi': 'Residencia',
        'local_ocor': 'Lugar_suceso',
        'out_vezes': 'Más_veces',
        'les_autop': 'Autolesiones',
        'viol_fisic': 'Violencia_fisica',
        'viol_psico': 'Violencia_psicologica',
        'viol_sexu': 'Violencia_sexual',
        'num_envolv': 'Involucrados',
        'autor_sexo': 'sexo_autor',
        'orient_sex': 'Orientación_sexual',
        'ident_gen': 'Identidad',
        'idae': 'Edad_N',
        'mes_noti': 'Mes_notificación',
        'mun_gr': 'Municipio'
    }
    df = df.rename(columns={k: v for k, v in renombres.items() if k in df.columns})
    
    # Paso 6: Añadir franjas de edad
    if 'Edad_N' in df.columns:
        edad_num = pd.to_numeric(df['Edad_N'], errors='coerce')
        df['Franja_edad'] = ((edad_num // 10) * 10).astype('Int64')
        df['Franja_edad_3'] = ((edad_num // 3) * 3).astype('Int64')
        
    return df_raw, df

try:
    if uploaded_file is not None:
        df_raw, df = cargar_y_limpiar_datos(uploaded_file)
    else:
        df_raw, df = cargar_y_limpiar_datos(ruta_defecto)
except FileNotFoundError:
    st.warning(f"⚠️ No se encontró el archivo por defecto en `{ruta_defecto}`. Por favor, sube el archivo `data_2025.csv` desde el panel lateral.")
    st.stop()
except Exception as e:
    st.error(f"Error al cargar los datos: {e}")
    st.stop()

# ==========================================
# Navegación por pestañas
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "👀 Primera Exploración",
    "📊 Estadística Descriptiva",
    "🧹 Limpieza de Datos",
    "📈 Análisis Univariado"
])

# --- TAB 1: Primera Exploración ---
with tab1:
    st.header("👀 Paso 2: Primera Exploración")
    
    col1, col2 = st.columns(2)
    col1.metric("Filas", df_raw.shape[0])
    col2.metric("Columnas", df_raw.shape[1])
    
    st.subheader("2.1 Primeras filas del dataset original")
    st.dataframe(df_raw.head(10), use_container_width=True)
    
    st.subheader("2.3 Información general (df.info())")
    buffer = io.StringIO()
    df_raw.info(buf=buffer)
    st.text(buffer.getvalue())
    
    st.subheader("2.4 Columnas disponibles")
    st.write(df_raw.columns.tolist())

# --- TAB 2: Estadística Descriptiva ---
with tab2:
    st.header("📊 Paso 3: Estadística Descriptiva")
    
    st.subheader("3.1 Resumen general (Dataset Original)")
    st.dataframe(df_raw.describe(include="all"), use_container_width=True)
    
    st.subheader("3.2 Resumen del Dataset Procesado")
    st.dataframe(df.describe(include="all"), use_container_width=True)

# --- TAB 3: Limpieza de Datos ---
with tab3:
    st.header("🧹 Paso 4, 5 y 6: Limpieza y Transformación de Datos")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("4.1 Valores faltantes (Dataset Original)")
        nulls_orig = df_raw.isnull().sum()
        st.dataframe(nulls_orig[nulls_orig > 0].rename("Nulos"), use_container_width=True)
        
    with col_b:
        st.subheader("4.2 Porcentaje de valores faltantes (%)")
        missing_percent = (df_raw.isnull().sum() / len(df_raw)) * 100
        st.dataframe(missing_percent[missing_percent > 0].round(2).rename("% Nulos"), use_container_width=True)
        
    st.subheader("4.5 Valores faltantes tras limpieza y creación de nuevas variables")
    st.dataframe(df.isnull().sum().rename("Nulos post-limpieza"), use_container_width=True)
    
    st.subheader("Vista previa del Dataset Limpio y Renombrado")
    st.dataframe(df.head(10), use_container_width=True)

# --- TAB 4: Análisis Univariado ---
with tab4:
    st.header("📈 Paso 7: Análisis Univariado")
    
    variables_categoricas = [
        'Raza', 'Residencia', 'Lugar_suceso', 'Más_veces', 'Autolesiones',
        'Violencia_fisica', 'Violencia_psicologica', 'Violencia_sexual',
        'sexo_autor', 'Orientación_sexual', 'Identidad', 'Mes_notificación',
        'Municipio', 'Franja_edad', 'Franja_edad_3'
    ]
    vars_disponibles = [v for v in variables_categoricas if v in df.columns]
    
    var_seleccionada = st.selectbox("Selecciona una variable categórica para visualizar:", vars_disponibles)
    
    top_n = st.slider("Número máximo de categorías a mostrar (Top N):", min_value=3, max_value=30, value=10)
    
    if var_seleccionada:
        conteos = df[var_seleccionada].value_counts(dropna=False).head(top_n)
        conteos.index = conteos.index.fillna("Nulo / NaN").astype(str)
        
        col_graf, col_tab = st.columns([2, 1])
        
        with col_graf:
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x=conteos.values, y=conteos.index, palette="viridis", ax=ax)
            ax.set_title(f"Distribución de {var_seleccionada} (Top {top_n})")
            ax.set_xlabel("Frecuencia")
            ax.set_ylabel(var_seleccionada)
            st.pyplot(fig)
            plt.close(fig)
            
        with col_tab:
            st.write("**Tabla de Frecuencias**")
            tabla_freq = pd.DataFrame({
                "Frecuencia": conteos.values,
                "Porcentaje (%)": (conteos.values / len(df) * 100).round(2)
            }, index=conteos.index)
            st.dataframe(tabla_freq, use_container_width=True)