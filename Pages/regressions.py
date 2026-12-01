from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    mean_squared_error,
    r2_score,
    mean_absolute_error,
)

# Configuración general de la página
st.set_page_config(
    page_title="Modelos de Regresión - Violencia sexual",
    page_icon="📊",
    layout="wide",
)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

FEATURES_CATEGORICAS = [
    "Raza",
    "Lugar_suceso",
    "Más_veces",
    "Autolesiones",
    "Violencia_fisica",
    "Violencia_psicologica",
    "Involucrados",
    "sexo_autor",
    "Orientación_sexual",
    "Identidad",
    "Municipio",
]
FEATURES_NUMERICAS = ["Edad_N", "Mes_notificación"]


def resolver_ruta_parquet() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidatas = [
        base_dir / "../Data_tmp/df_EDA.parquet",
        base_dir / "Data_tmp/df_EDA.parquet",
    ]
    for ruta in candidatas:
        if ruta.exists():
            return ruta.resolve()
    return candidatas[0].resolve()


@st.cache_data(show_spinner="Cargando y preparando datos...")
def cargar_y_preparar_datos(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    data = df.copy()

    data["Edad_N"] = pd.to_numeric(data["Edad_N"], errors="coerce")
    data = data.dropna(subset=["Edad_N"]).copy()

    for col in FEATURES_CATEGORICAS:
        if col in data.columns:
            data[col] = data[col].fillna("Desconocido").astype(str)

    if "Mes_notificación" in data.columns:
        data["Mes_notificación"] = pd.to_numeric(
            data["Mes_notificación"], errors="coerce"
        )
        data["Mes_notificación"] = data["Mes_notificación"].fillna(
            data["Mes_notificación"].median()
        )

    return data


@st.cache_resource(show_spinner="Entrenando modelo de Regresión Logística...")
def entrenar_modelo_logistico(data: pd.DataFrame):
    df_log = data[data["Violencia_sexual"].isin(["Sim", "Não"])].copy()
    df_log["target"] = (df_log["Violencia_sexual"] == "Sim").astype(int)

    cols_num = [c for c in FEATURES_NUMERICAS if c in df_log.columns]
    cols_cat = [c for c in FEATURES_CATEGORICAS if c in df_log.columns]

    X = df_log[cols_num + cols_cat]
    y = df_log["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cols_num),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cols_cat),
        ]
    )

    modelo_log = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    modelo_log.fit(X_train, y_train)

    y_pred = modelo_log.predict(X_test)
    y_proba = modelo_log.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    report_dict = classification_report(
        y_test, y_pred, target_names=["Não (0)", "Sim (1)"], output_dict=True
    )
    report_df = pd.DataFrame(report_dict).transpose()
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    ohe_features = (
        modelo_log.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(cols_cat)
    )
    all_features = np.concatenate([cols_num, ohe_features])
    coeficientes = modelo_log.named_steps["classifier"].coef_[0]

    df_importancia = pd.DataFrame(
        {
            "Variable": all_features,
            "Coeficiente": coeficientes,
            "Odds_Ratio": np.exp(coeficientes),
        }
    ).sort_values(by="Coeficiente", ascending=False)

    return {
        "pipeline": modelo_log,
        "X_test": X_test,
        "y_test": y_test,
        "auc": auc,
        "report_df": report_df,
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
        "df_importancia": df_importancia,
        "cols_num": cols_num,
        "cols_cat": cols_cat,
    }


@st.cache_resource(show_spinner="Entrenando modelo de Regresión Ridge...")
def entrenar_modelo_ridge(data: pd.DataFrame, alpha: float = 1.0):
    df_lin = data.copy()
    df_lin["Violencia_sexual"] = (
        df_lin["Violencia_sexual"].fillna("Desconocido").astype(str)
    )

    cat_lin = [c for c in (FEATURES_CATEGORICAS + ["Violencia_sexual"]) if c in df_lin.columns]
    num_lin = [c for c in ["Mes_notificación"] if c in df_lin.columns]

    X_lin = df_lin[num_lin + cat_lin]
    y_lin = df_lin["Edad_N"]

    X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
        X_lin, y_lin, test_size=0.2, random_state=42
    )

    preprocessor_lin = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_lin),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_lin),
        ]
    )

    modelo_ridge = Pipeline(
        steps=[
            ("preprocessor", preprocessor_lin),
            ("regressor", Ridge(alpha=alpha)),
        ]
    )

    modelo_ridge.fit(X_train_l, y_train_l)
    y_pred_l = modelo_ridge.predict(X_test_l)

    mae = mean_absolute_error(y_test_l, y_pred_l)
    rmse = float(np.sqrt(mean_squared_error(y_test_l, y_pred_l)))
    r2 = r2_score(y_test_l, y_pred_l)

    return {
        "pipeline": modelo_ridge,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "y_test": y_test_l,
        "y_pred": y_pred_l,
    }


# --- Interfaz principal ---
st.title("Modelos de Regresión lineal y logistica")
st.markdown(
    "Exploración interactiva de dos enfoques de modelado sobre el dataset: "
)

st.markdown(
    "**Regresión Logística** para estimar la probabilidad de `Violencia_sexual`"
)

st.markdown(
    "**Regresión Lineal Regularizada (Ridge)** para modelar la edad (`Edad_N`)"
)

parquet_path = resolver_ruta_parquet()
if not parquet_path.exists():
    st.error(
        f"No se encontró el archivo `{parquet_path}`. "
        "Verifica que `Data_tmp/df_EDA.parquet` exista en tu repositorio."
    )
    st.stop()

data = cargar_y_preparar_datos(str(parquet_path))

# Barra lateral con resumen y controles
with st.sidebar:
    st.header("Resumen del dataset")
    st.metric("Registros válidos (Edad_N)", f"{len(data):,}".replace(",", "."))
    st.metric("Columnas", f"{data.shape[1]}")
    mostrar_preview = st.checkbox("Mostrar primeras filas", value=False)
    st.divider()
    alpha_ridge = st.slider(
        "Parámetro de regularización (Ridge alpha)",
        min_value=0.1,
        max_value=20.0,
        value=1.0,
        step=0.1,
    )

if mostrar_preview:
    st.subheader("Vista previa de los datos")
    st.dataframe(data.head(10), use_container_width=True)

tab_log, tab_ridge, tab_sim = st.tabs(
    [
        "Caso A: Regresión Logística (Violencia sexual)",
        "Caso B: Regresión Ridge (Edad_N)",
        "Simulador de predicción",
    ]
)

# ------------------------------------------
# --- PESTAÑA 1: REGRESIÓN LOGÍSTICA ---
# ------------------------------------------
with tab_log:

    with st.container(border=True):
        st.markdown("""Este modelo estima qué factores (**edad**, **lugar del suceso**, **sexo del autor**, **concurrencia con violencia física o psicológica**, entre otros) aumentan o disminuyen la probabilidad de que el caso notificado involucre violencia sexual.""")
    
    # ---

    res_log = entrenar_modelo_logistico(data)

    col1, col2, col3 = st.columns(3)
    col1.metric("ROC-AUC Score", f"{res_log['auc']:.4f}")
    col2.metric("Accuracy", f"{res_log['report_df'].loc['accuracy', 'precision']:.4f}")
    col3.metric(
        "Recall clase 'Sim (1)'",
        f"{res_log['report_df'].loc['Sim (1)', 'recall']:.4f}",
    )

    # ---

    st.subheader("Reporte de clasificación y Matriz de confusión")
    
    c_rep, c_cm = st.columns([1.4, 1])
    with c_rep:
        st.dataframe(
            res_log["report_df"].style.format("{:.3f}", na_rep="-"),
            use_container_width=True,
        )
    with c_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            res_log["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Não (0)", "Sim (1)"],
            yticklabels=["Não (0)", "Sim (1)"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicción")
        ax_cm.set_ylabel("Valor real")
        ax_cm.set_title("Matriz de confusión")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    # ---

    with st.container(border=True):
            st.markdown("""En análisis de datos profesional, no basta con predecir; hay que explicar qué variables pesan más en el modelo.""")
        
    # ---

    st.subheader("Factores asociados y Curva ROC")
    c_coef, c_roc = st.columns([1.5, 1])

    with c_coef:
        n_top = st.slider("Cantidad de factores extremos a mostrar", 5, 20, 10, key="top_k")
        df_imp = res_log["df_importancia"]
        top_extremos = pd.concat([df_imp.head(n_top), df_imp.tail(n_top)])

        fig_coef, ax_coef = plt.subplots(figsize=(10, 8))
        sns.barplot(
            data=top_extremos,
            x="Coeficiente",
            y="Variable",
            hue="Variable",
            palette="coolwarm",
            legend=False,
            ax=ax_coef,
        )
        ax_coef.set_title(
            "Top Factores Asociados a Violencia Sexual (Coeficientes Regresión Logística)"
        )
        ax_coef.axvline(0, color="black", linestyle="--")
        plt.tight_layout()
        st.pyplot(fig_coef)
        plt.close(fig_coef)

    with c_roc:
        fig_roc, ax_roc = plt.subplots(figsize=(6, 6))
        ax_roc.plot(
            res_log["fpr"],
            res_log["tpr"],
            label=f"ROC curve (AUC = {res_log['auc']:.4f})",
        )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("Curva ROC")
        ax_roc.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_roc)
        plt.close(fig_roc)

    with st.expander("Ver tabla completa de coeficientes y Odds Ratios"):
        st.dataframe(res_log["df_importancia"], use_container_width=True)

# ------------------------------------------
# --- PESTAÑA 2: REGRESIÓN RIDGE ---
# ------------------------------------------
with tab_ridge:

    with st.container(border=True):
            st.markdown("""Este modelo estima qué factores (**edad**, **lugar del suceso**, **sexo del autor**, **concurrencia con violencia física o psicológica**, entre otros) aumentan o disminuyen la probabilidad de que el caso notificado involucre violencia sexual.""")
        
    # ---

    res_ridge = entrenar_modelo_ridge(data, alpha=alpha_ridge)

    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (Error Absoluto Medio)", f"{res_ridge['mae']:.2f} años")
    m2.metric("RMSE (Raíz del Error Cuadrático Medio)", f"{res_ridge['rmse']:.2f} años")
    m3.metric("R² (Varianza explicada)", f"{res_ridge['r2']:.4f}")

    fig_disp, ax_disp = plt.subplots(figsize=(8, 5))
    ax_disp.scatter(res_ridge["y_test"], res_ridge["y_pred"], alpha=0.25, s=12)
    min_val = min(res_ridge["y_test"].min(), res_ridge["y_pred"].min())
    max_val = max(res_ridge["y_test"].max(), res_ridge["y_pred"].max())
    ax_disp.plot([min_val, max_val], [min_val, max_val], "--", color="red")
    ax_disp.set_xlabel("Edad real (Edad_N)")
    ax_disp.set_ylabel("Edad predicha")
    ax_disp.set_title(f"Edad real vs. predicha (Ridge, alpha={alpha_ridge})")
    plt.tight_layout()
    st.pyplot(fig_disp)
    plt.close(fig_disp)

# ------------------------------------------
# --- PESTAÑA 3: SIMULADOR ---
# ------------------------------------------
with tab_sim:
    st.subheader("Simular probabilidad de Violencia Sexual")
    res_log = entrenar_modelo_logistico(data)

    entrada = {}
    col_a, col_b = st.columns(2)
    with col_a:
        entrada["Edad_N"] = st.number_input(
            "Edad_N",
            min_value=0.0,
            max_value=120.0,
            value=float(data["Edad_N"].median()),
            step=1.0,
        )
        entrada["Mes_notificación"] = st.slider(
            "Mes_notificación",
            min_value=1,
            max_value=12,
            value=int(data["Mes_notificación"].median()),
        )

    for idx, col in enumerate(res_log["cols_cat"]):
        opciones = sorted(data[col].unique().tolist())
        default_idx = opciones.index("Desconocido") if "Desconocido" in opciones else 0
        destino = col_a if idx % 2 == 0 else col_b
        entrada[col] = destino.selectbox(col, options=opciones, index=default_idx)

    if st.button("Calcular probabilidad", type="primary"):
        df_input = pd.DataFrame([entrada])[res_log["cols_num"] + res_log["cols_cat"]]
        prob = float(res_log["pipeline"].predict_proba(df_input)[0, 1])
        st.success(f"Probabilidad estimada de `Violencia_sexual = Sim`: **{prob:.2%}**")