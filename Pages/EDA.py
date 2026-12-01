import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from pathlib import Path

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

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data_tmp" / "df_pre.parquet"

# ---------------------------------------------------------
# 1. CARGA INTERNA
# ---------------------------------------------------------

@st.cache_data
def load_pre_eda(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path)
    return None

st.sidebar.header("📥 Nuevo Dataset")
uploaded_file = st.sidebar.file_uploader("Sube tu archivo CSV (separado por ';')", type=["csv"])

@st.cache_data
def cargar_y_limpiar_datos(fuente):
    df_raw = pd.read_csv(fuente, sep=";", encoding="utf-8")
    df = df_raw.copy()
            
    return df_raw, df

try:
    if uploaded_file is not None:
        df_raw, df = cargar_y_limpiar_datos(uploaded_file)
    else:
        df_raw = load_pre_eda(DATA_PATH)
        df = df_raw.copy()
except FileNotFoundError:
    st.warning(f"⚠️ No se encontró el archivo por defecto. Por favor, sube el archivo desde el panel lateral.")
    st.stop()
except Exception as e:
    st.error(f"Error al cargar los datos: {e}")
    st.stop()

st.divider()

# --- Pestañas principales ---
tab_eda, tab_univariado, tab_bivariado, tab_multivariado, tab_feature, tab_conclusiones = st.tabs([
    "🗂️ EDA",
    "📈 Univariado",
    "📈 Bivariado",
    "📈 Multivariado",
    "📈 Feature",
    "🔮 Conclusiones",
])

with tab_eda:
    # ---------------------------------------------------------
    # SECCIÓN 1: Exploración inicial
    # ---------------------------------------------------------
    st.header("1. Primera Exploración del Dataset")

    col1, col2 = st.columns(2)
    col1.metric("Total de Filas", f"{df.shape[0]:,}")
    col2.metric("Total de Columnas (limpias)", df.shape[1])

    # ---

    st.subheader("Primeras filas (`df.head()`)")
    st.dataframe(df.head(10), use_container_width=True)

    # ---

    col_info, col_cols = st.columns([1.4, 1], gap="large")

    with col_info:
        st.markdown("#### Resumen `df.info()`")
        buffer = io.StringIO()
        df.info(buf=buffer)
        texto_info = buffer.getvalue()
        
        st.code(texto_info, language="text")

    with col_cols:
        st.markdown("#### Columnas disponibles")
        st.write(df.columns.tolist())

    st.divider()

    # ---------------------------------------------------------
    # SECCIÓN 2: Estadistica descriptiva
    # ---------------------------------------------------------
    st.header("2. Estadistica descriptiva")

    st.subheader("df.describe()")
    modo = st.radio(
        "Tipo de variables a resumir",
        ["Numéricas", "Todas (incluye categóricas / texto)"],
        horizontal=True,
        key="tipo_describe",
    )

    if modo == "Numéricas":
        desc = df.describe().T.round(2)
    else:
        desc = df.describe(include="all").T

    st.dataframe(desc, use_container_width=True)

    st.divider()

    # ---------------------------------------------------------
    # SECCIÓN 3: Limpieza de datos
    # ---------------------------------------------------------
    st.header("3. Limpieza de datos")

    st.subheader("Tipos de datos y valores no nulos")
    info_df = pd.DataFrame({
        "Columna": df.columns,
        "Tipo de Dato": df.dtypes.astype(str),
        "Valores No Nulos": df.notnull().sum().values,
        "Valores Nulos": df.isnull().sum().values, 
        "% nulos": (df.isnull().sum() / len(df)) * 100
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)

    # ---

    st.subheader("Eliminar columnas irrelevantes para el estudio")

    st.write(f"cs_sexo , dt_nasc")

    columnas_a_borrar = ['cs_sexo', 'dt_nasc']

    # Eliminamos las columnas
    df = df.drop(columns=columnas_a_borrar)

    st.dataframe(df.head(10), use_container_width=True)

    # ---

    st.subheader("Imputar valores faltantes")

    # Limpieza de edad y fechas
    df["idae"] = pd.to_numeric(df["nu_idade_n"].astype(str).str.replace(",", "."), errors="coerce")
    df["dt_notific"] = pd.to_datetime(df["dt_notific"], errors="coerce")
    df["mes_noti"] = df["dt_notific"].dt.month

    # Agrupación de municipios (Top 10 + 'Outros')
    top_municipios = df["id_mn_resi"].value_counts().nlargest(10).index
    df["mun_gr"] = np.where(df["id_mn_resi"].isin(top_municipios), df["id_mn_resi"], "Outros")

    st.dataframe(df.head(10), use_container_width=True)

    st.divider()

    # ---------------------------------------------------------
    # SECCIÓN 4: Renombrar columnas
    # ---------------------------------------------------------
    st.header("4. Renombrar columnas")

    df = df.rename(columns={'dt_notific': 'Fecha_notificacion', 'nu_idade_n': 'Edad', 'cs_raca': 'Raza', 'id_mn_resi': 'Residencia', 'local_ocor': 'Lugar_suceso', 'out_vezes': 'Más_veces', 'les_autop': 'Autolesiones', 'viol_fisic': 'Violencia_fisica', 'viol_psico': 'Violencia_psicologica', 'viol_sexu': 'Violencia_sexual', 'num_envolv': 'Involucrados', 'autor_sexo': 'sexo_autor', 'orient_sex': 'Orientación_sexual', 'ident_gen': 'Identidad', 'idae': 'Edad_N', 'mes_noti': 'Mes_notificación', 'mun_gr': 'Municipio'})

    tabla_fija = pd.DataFrame(
        {
            "Columna A": [
                "dt_notific", 
                "nu_idade_n", 
                "cs_raca", 
                "id_mn_resi", 
                "local_ocor", 
                "out_vezes", 
                "les_autop", 
                "viol_fisic", 
                "viol_psico", 
                "viol_sexu", 
                "num_envolv", 
                "autor_sexo", 
                "orient_sex", 
                "ident_gen", 
                "idae", 
                "mes_noti", 
                "mun_gr"
            ],
            "Columna B": [
                "Fecha_notificacion", 
                "Edad", 
                "Raza", 
                "Residencia", 
                "Lugar_suceso", 
                "Más_veces", 
                "Autolesiones", 
                "Violencia_fisica", 
                "Violencia_psicologica", 
                "Violencia_sexual", 
                "Involucrados", 
                "sexo_autor", 
                "Orientación_sexual", 
                "Identidad", 
                "Edad_N", 
                "Mes_notificación", 
                "Municipio",
            ],
        }
    )

    st.dataframe(
        tabla_fija,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Columna A": st.column_config.TextColumn("Valor antiguo", width="medium"),
            "Columna B": st.column_config.TextColumn("Valor nuevo", width="large"),
        },
    )

    st.dataframe(df.head(10), use_container_width=True)

    st.divider()

    # ---------------------------------------------------------
    # SECCIÓN 5: Añadir columnas
    # ---------------------------------------------------------
    st.header("5. Añadir columnas")

    # Buscamos en que año nos encontramos
    from datetime import datetime
    año_actual = datetime.now().year

    edad_num = pd.to_numeric(df['Edad_N'], errors='coerce')
    # Franjas de 10 años
    df['Franja_edad'] = ((edad_num // 10) * 10).astype('Int64')
    # Franjas de 3 años
    df['Franja_edad_3'] = ((edad_num // 3) * 3).astype('Int64')

    st.dataframe(df.head(10), use_container_width=True)
    
with tab_univariado:
    st.header("Análisis unitivariado")

    cat_cols = ['Raza', 'Lugar_suceso', 'Más_veces', 'Autolesiones', 'Violencia_fisica', 'Violencia_psicologica', 'Violencia_sexual', 'sexo_autor', 'Orientación_sexual', 'Identidad', 'Mes_notificación', 'Municipio']
    total = len(df)

    st.subheader("Distribución de variables categóricas")

    col_izq, col_der = st.columns(2, gap="medium")
    columnas_ui = [col_izq, col_der]

    for i, col in enumerate(cat_cols):
        if col not in df.columns:
            continue

        fig, ax = plt.subplots(figsize=(8, 4))
        orderd = df[col].value_counts().index

        sns.countplot(data=df, x=col, order=orderd, hue=col, palette="viridis", legend=False, ax=ax)

        ax.set_title(f"Frecuencia de la variable: {col}")
        ax.set_ylabel("Cantidad")
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")

        # Mostrar porcentajes sobre las barras
        for p in ax.patches:
            height = p.get_height()
            if total > 0:
                ax.annotate(f"{height / total * 100:.1f}%", (p.get_x() + p.get_width() / 2.0, height), ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")

        fig.tight_layout()

        with columnas_ui[i % 2]:
            st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    # ---

    col = "Residencia"

    # 1. Obtener el Top 10 de categorías más frecuentes
    orderd = df[col].value_counts().head(10).index
    df_top = df[df[col].isin(orderd)]

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df_top, x=col, order=orderd, hue=col, palette="viridis", legend=False, ax=ax)

    ax.set_title(f"Top {10} frecuencias de la variable: {col}")
    ax.set_ylabel("Cantidad")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")

    # Porcentaje respecto al total del DataFrame (o usa len(df_top) si quieres sobre el Top 10)
    total = len(df)
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{height / total * 100:.1f}%",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ---

    st.subheader("Distribución de variables numéricas")

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    sns.histplot(df["Franja_edad_3"], bins=5, kde=True, ax=axes[0], color="skyblue")
    axes[0].set_title("Distribución de Edad")

    sns.histplot(df["Involucrados"], bins=5, kde=True, ax=axes[1], color="salmon")
    axes[1].set_title("Distribución de Involucrados")

    sns.histplot(df["Edad_N"], bins=10, kde=True, ax=axes[2], color="lightgreen")
    axes[2].set_title("Distribución de Edad_N")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ---

    st.subheader("Variables numéricas - Franja de edad - Box Plot")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df[["Franja_edad_3"]], palette="Set2", ax=ax)
    ax.set_title("Diagrama de Caja - Calificaciones de Franja de edad")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ---

    st.subheader("Auditoria de nulos e ignorados")

    auditoria = pd.DataFrame(
        {
            "Nulos (NaN)": df.isna().sum(),
            "% Nulos": (df.isna().mean() * 100).round(2),
            "Ignorado": (df == "Ignorado").sum(),
            "% Ignorado": ((df == "Ignorado").mean() * 100).round(2),
        }
    )

    st.dataframe(
        auditoria,
        use_container_width=True,
        column_config={
            "% Nulos": st.column_config.NumberColumn("% Nulos", format="%.2f%%"),
            "% Ignorado": st.column_config.NumberColumn("% Ignorado", format="%.2f%%"),
        },
    )    

with tab_bivariado:
    st.header("Análisis bivariado")
    
    df_valid = df[df["Violencia_fisica"].isin(["Sim", "Não"])].copy()

    if df_valid.empty:
        st.warning("No hay registros válidos para Violencia_fisica en ['Sim', 'Não'].")
        st.stop()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Edad según violencia física
    sns.boxplot(
        data=df_valid,
        x="Violencia_fisica",
        y="Edad_N",
        hue="Violencia_fisica",
        palette="Set2",
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Distribución de Edad por Violencia Física")

    # 2. Top 6 lugares de ocurrencia
    top_loc = df["Lugar_suceso"].value_counts().head(6).index
    sns.countplot(
        data=df_valid[df_valid["Lugar_suceso"].isin(top_loc)],
        y="Lugar_suceso",
        hue="Violencia_fisica",
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Violencia Física por Lugar de Ocurrencia")

    # 3. Sexo del autor vs Violencia Física
    sns.countplot(
        data=df_valid,
        x="sexo_autor",
        hue="Violencia_fisica",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Violencia Física según Sexo del Autor")

    # 4. Evolución mensual de notificaciones
    serie_mensual = (
        df_valid.groupby(["Fecha_notificacion", "Violencia_fisica"], observed=False)
        .size()
        .unstack(fill_value=0)
    )
    serie_mensual.plot(kind="line", marker="o", ax=axes[1, 1])
    axes[1, 1].set_title("Notificaciones Mensuales (2025)")
    axes[1, 1].set_xlabel("Mes")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    
with tab_multivariado:
    st.header("Análisis multivariado")

    @st.cache_data(show_spinner="Calculando variables y matriz de correlación...")
    def preparar_correlaciones(dataframe: pd.DataFrame):
        df_eda = dataframe.copy()

        fecha = pd.to_datetime(df_eda["Fecha_notificacion"], errors="coerce")
        df_eda["mes_notific"] = fecha.dt.month
        df_eda["dia_semana"] = fecha.dt.day_of_week
        df_eda["es_fin_de_semana"] = df_eda["dia_semana"].isin([5, 6]).astype(int)
        df_eda["es_menor_edad"] = (df_eda["Edad_N"] < 18).astype(int)
        df_eda["es_residencia"] = (df_eda["Lugar_suceso"] == "Residencia").astype(int)
        df_eda["reincidencia_bin"] = (df_eda["Más_veces"] == "Sim").astype(int)

        cols_viol = [
            "Violencia_fisica",
            "Violencia_psicologica",
            "Violencia_sexual",
            "Autolesiones",
        ]
        for col in cols_viol:
            df_eda[col + "_bin"] = np.where(
                df_eda[col] == "Sim",
                1,
                np.where(df_eda[col] == "Não", 0, np.nan),
            )

        cols_bin = [c + "_bin" for c in cols_viol]
        df_eda["num_tipos_violencia"] = df_eda[cols_bin].sum(axis=1, min_count=1)

        cols_corr = [
            "Edad_N",
            "mes_notific",
            "dia_semana",
            "es_fin_de_semana",
            "es_menor_edad",
            "es_residencia",
            "reincidencia_bin",
            *cols_bin,
            "num_tipos_violencia",
        ]
        corr_matrix = df_eda[cols_corr].corr()
        return df_eda, corr_matrix


    df_eda, corr_matrix = preparar_correlaciones(df)

    # 1. Matriz de correlación
    st.markdown("#### Matriz de correlación")
    st.dataframe(corr_matrix.round(3), use_container_width=True)

    # 2. Heatmap
    st.markdown("#### Mapa de calor de correlaciones")
    fig_heat, ax_heat = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax_heat,
    )
    ax_heat.set_title("Matriz de Correlación - Variables Numéricas y Binarias")
    fig_heat.tight_layout()
    st.pyplot(fig_heat, use_container_width=True)
    plt.close(fig_heat)

    # 3. Pairplot multivariado
    st.markdown("#### Pairplot multivariado")
    df_pair = df_eda[["Edad_N", "mes_notific", "num_tipos_violencia", "Violencia_fisica"]].dropna()
    df_pair = df_pair[df_pair["Violencia_fisica"].isin(["Sim", "Não"])]

    n_muestra = min(2500, len(df_pair))
    if n_muestra > 0:
        df_muestra = df_pair.sample(n=n_muestra, random_state=42)
        pairplot_fig = sns.pairplot(
            df_muestra,
            hue="Violencia_fisica",
            diag_kind="kde",
            corner=True,
            plot_kws={"alpha": 0.35, "s": 20},
        )
        pairplot_fig.figure.suptitle(
            f"Pairplot Multivariado por Violencia Física (Muestra n={n_muestra:,})",
            y=1.02,
        )
        st.pyplot(pairplot_fig.figure, use_container_width=True)
        plt.close(pairplot_fig.figure)
    else:
        st.info("No hay suficientes datos válidos para generar el pairplot.")

with tab_feature:
    st.header("Feature Engineering básico")

    NUEVAS_FEATURES = [
        "mes_notific",
        "dia_semana",
        "es_fin_de_semana",
        "es_menor_edad",
        "es_residencia",
        "reincidencia_bin",
        "municipio_grupo",
    ]

    @st.cache_data(show_spinner="Generando variables derivadas...")
    def crear_features(data: pd.DataFrame, top_municipios=None) -> pd.DataFrame:
        d = data.copy()

        if "Edad" in d.columns:
            d["Edad"] = pd.to_numeric(
                d["Edad"].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

        d["Fecha_notificacion"] = pd.to_datetime(d["Fecha_notificacion"], errors="coerce")

        # Features temporales
        d["mes_notific"] = d["Fecha_notificacion"].dt.month
        d["dia_semana"] = d["Fecha_notificacion"].dt.day_of_week
        d["es_fin_de_semana"] = d["dia_semana"].isin([5, 6]).astype(int)

        # Features de contexto y etapa vital
        d["es_menor_edad"] = (d["Edad_N"] < 18).astype(int)
        d["es_residencia"] = (d["Lugar_suceso"] == "Residencia").astype(int)
        d["reincidencia_bin"] = (d["Más_veces"] == "Sim").astype(int)

        # Feature geográfica controlada
        if top_municipios is None:
            top_municipios = d["Residencia"].value_counts().nlargest(10).index.tolist()
        d["municipio_grupo"] = np.where(
            d["Residencia"].isin(top_municipios),
            d["Residencia"],
            "Outros",
        )
        return d

    st.subheader("Ingeniería de características")

    df_fe = crear_features(df)
    st.session_state["df_fe"] = df_fe

    st.success(f"Nuevas columnas creadas: {', '.join(f'`{c}`' for c in NUEVAS_FEATURES)}")

    # Vista previa de las nuevas columnas junto a las columnas base usadas
    cols_preview = [c for c in ["Residencia", "Edad_N", *NUEVAS_FEATURES] if c in df_fe.columns]
    st.dataframe(df_fe[cols_preview].head(10), use_container_width=True, hide_index=True)

with tab_conclusiones:
    st.subheader("Conclusiones")

    # Métricas principales para dar impacto visual rápido
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registros (2025)", "48.846")
    m2.metric("Edad media / mediana", "30,48 / 28,0")
    m3.metric("En residencia", "68,9%")
    m4.metric("Menores de 18 años", "22,8%")

    col_calidad, col_patrones = st.columns(2, gap="large")

    with col_calidad:
        with st.container(border=True):
            st.markdown("### Calidad y estructura de los datos")
            st.markdown(
                "El dataset reúne **48.846 registros de 2025** donde todas las "
                "notificaciones corresponden a sexo femenino (`cs_sexo = Feminino`), "
                "con **edad media de 30,48 años** (mediana de **28,0**) y presencia "
                "de valores faltantes (`NaN`) y categorías **\"Ignorado\"** que "
                "requieren tratamiento explícito antes de modelar."
            )

    with col_patrones:
        with st.container(border=True):
            st.markdown("### Patrones exploratorios y multivariados")
            st.markdown(
                "La residencia concentra la mayoría de las notificaciones (**68,9%**), "
                "los menores de 18 años (**22,8%**) muestran una relación marcada "
                "con la violencia sexual, y los casos reiterados (`out_vezes = Sim`) "
                "se asocian con el ámbito residencial."
            )

st.divider()