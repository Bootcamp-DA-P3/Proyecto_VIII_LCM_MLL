from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Configuración general de la página
st.set_page_config(
    page_title="Modelos de predicción - Violencia sexual",
    page_icon="📊",
    layout="wide",
)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

MODEL_PATH = Path(__file__).resolve().parent.parent / "Models" / "model_predi.pkl"

# --- Interfaz principal ---
st.title("Modelos de Predicción")
st.markdown(
    "Machine Learning - Predicción"
)

@st.cache_resource(show_spinner="Cargando modelo entrenado...")
def cargar_artefacto(ruta: Path):
    if not ruta.exists():
        return None
    return joblib.load(ruta)


def preparar_entrada_ml(data: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    df_prep = data.copy()

    if "Dia_semana_notif" not in df_prep.columns:
        if "Fecha_notificacion" in df_prep.columns:
            dt_notif = pd.to_datetime(df_prep["Fecha_notificacion"], errors="coerce")
            df_prep["Dia_semana_notif"] = dt_notif.dt.dayofweek.astype("float64")
        else:
            df_prep["Dia_semana_notif"] = np.nan

    for col in feature_columns:
        if col not in df_prep.columns:
            df_prep[col] = np.nan

    X_out = df_prep[feature_columns].copy()
    for col in X_out.columns:
        if pd.api.types.is_numeric_dtype(X_out[col]) and not pd.api.types.is_bool_dtype(X_out[col]):
            X_out[col] = pd.to_numeric(X_out[col], errors="coerce").astype("float64")
        else:
            X_out[col] = X_out[col].where(X_out[col].notna(), np.nan).astype(str)
            X_out.loc[X_out[col] == "nan", col] = np.nan

    return X_out


artefacto = cargar_artefacto(MODEL_PATH)
if artefacto is None:
    st.error(f"No se encontró el modelo en `{MODEL_PATH}`. Ejecuta primero el notebook de entrenamiento.")
    st.stop()

pipeline = artefacto["pipeline"]
model_name = artefacto.get("model_name", "Modelo")
target_col = artefacto.get("target_col", "Violencia_sexual")
feature_columns = artefacto["feature_columns"]

# 1. Ficha de métricas del modelo
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modelo", model_name)
c2.metric("ROC-AUC (Test)", f"{artefacto.get('test_roc_auc', 0):.4f}")
c3.metric("F1-Score (Test)", f"{artefacto.get('test_f1', 0):.4f}")
c4.metric("Variables", len(feature_columns))

st.divider()

tab_simulador, tab_lote = st.tabs(["Simulador de caso", "Predicción sobre dataset"])

# 2. Simulador individual
with tab_simulador:
    st.subheader("Estimación para un caso individual")

    df_ref = st.session_state.get("df_fe", st.session_state.get("df"))

    def opciones_o_defecto(col: str, fallback: list[str]) -> list[str]:
        if df_ref is not None and col in df_ref.columns:
            vals = df_ref[col].dropna().astype(str).unique().tolist()
            vals = [v for v in vals if v != "nan"]
            if vals:
                return sorted(vals)[:30]
        return fallback

    with st.form("form_pred_individual"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            edad_n = st.number_input("Edad_N", min_value=0.0, max_value=120.0, value=15.0, step=1.0)
            mes_notif = st.slider("Mes_notificación", min_value=1, max_value=12, value=9)
            dia_sem = st.selectbox(
                "Día de la semana (0=Lun ... 6=Dom)",
                options=[0, 1, 2, 3, 4, 5, 6],
                index=0,
            )
            viol_fisica = st.selectbox("Violencia_fisica", opciones_o_defecto("Violencia_fisica", ["Sim", "Não", "Ignorado"]))

        with col_b:
            viol_psico = st.selectbox("Violencia_psicologica", opciones_o_defecto("Violencia_psicologica", ["Sim", "Não", "Ignorado"]))
            autolesiones = st.selectbox("Autolesiones", opciones_o_defecto("Autolesiones", ["Não", "Sim", "Ignorado"]))
            lugar_suceso = st.selectbox("Lugar_suceso", opciones_o_defecto("Lugar_suceso", ["Residencia", "Via pública", "Outro", "Ignorado"]))
            mas_veces = st.selectbox("Más_veces", opciones_o_defecto("Más_veces", ["Sim", "Não", "Ignorado"]))

        with col_c:
            sexo_autor = st.selectbox("sexo_autor", opciones_o_defecto("sexo_autor", ["Masculino", "Feminino", "Ambos os sexos", "Ignorado"]))
            raza = st.selectbox("Raza", opciones_o_defecto("Raza", ["Parda", "Branca", "Preta", "Ignorado"]))
            involucrados = st.selectbox("Involucrados", opciones_o_defecto("Involucrados", ["Um", "Dois ou mais", "Ignorado"]))
            municipio = st.selectbox("Municipio", opciones_o_defecto("Municipio", ["Outros"]))

        umbral = st.slider("Umbral de decisión (Probabilidad >= umbral -> Sim)", 0.10, 0.90, 0.50, 0.05)
        enviar = st.form_submit_button("Calcular probabilidad", type="primary")

    if enviar:
        entrada_dict = {col: np.nan for col in feature_columns}
        valores_ui = {
            "Edad_N": edad_n,
            "Franja_edad": (int(edad_n // 10) * 10) if edad_n < 80 else 80,
            "Franja_edad_3": edad_n,
            "Mes_notificación": mes_notif,
            "Dia_semana_notif": float(dia_sem),
            "Violencia_fisica": viol_fisica,
            "Violencia_psicologica": viol_psico,
            "Autolesiones": autolesiones,
            "Lugar_suceso": lugar_suceso,
            "Más_veces": mas_veces,
            "sexo_autor": sexo_autor,
            "Raza": raza,
            "Involucrados": involucrados,
            "Municipio": municipio,
            "Residencia": municipio,
        }
        for k, v in valores_ui.items():
            if k in entrada_dict:
                entrada_dict[k] = v

        df_caso = pd.DataFrame([entrada_dict])
        X_caso = preparar_entrada_ml(df_caso, feature_columns)
        prob_sim = float(pipeline.predict_proba(X_caso)[0, 1])
        pred_sim = int(prob_sim >= umbral)

        r1, r2 = st.columns(2)
        r1.metric("Probabilidad estimada (`Sim`)", f"{prob_sim:.2%}")
        r2.metric("Predicción según umbral", "Sim (1)" if pred_sim == 1 else "Não (0)")

# 3. Predicción por lotes y evaluación con umbral ajustable
with tab_lote:
    st.subheader("Predicción sobre el DataFrame de sesión")

    if df_ref is None or df_ref.empty:
        st.info("No hay un DataFrame cargado en `st.session_state` (`df` o `df_fe`).")
    else:
        umbral_lote = st.slider("Umbral de clasificación", 0.10, 0.90, 0.50, 0.05, key="umbral_lote")
        max_filas = st.slider(
            "Número máximo de filas a puntuar",
            min_value=500,
            max_value=len(df_ref),
            value=min(5000, len(df_ref)),
            step=500,
        )

        df_sub = df_ref.head(max_filas).copy()
        X_lote = preparar_entrada_ml(df_sub, feature_columns)
        probs = pipeline.predict_proba(X_lote)[:, 1]
        preds = (probs >= umbral_lote).astype(int)

        df_res = df_sub.copy()
        df_res["Prob_Violencia_sexual"] = np.round(probs, 4)
        df_res["Pred_Violencia_sexual"] = np.where(preds == 1, "Sim", "Não")

        cols_mostrar = [
            c for c in ["Fecha_notificacion", "Edad_N", "Lugar_suceso", "Violencia_fisica", target_col, "Prob_Violencia_sexual", "Pred_Violencia_sexual"]
            if c in df_res.columns
        ]
        st.dataframe(df_res[cols_mostrar].head(100), use_container_width=True, hide_index=True)

        # Si existe etiqueta válida, mostrar métricas y matriz de confusión al umbral elegido
        if target_col in df_sub.columns:
            mascara_validos = df_sub[target_col].isin(["Sim", "Não"])
            if mascara_validos.sum() > 0:
                y_true = (df_sub.loc[mascara_validos, target_col] == "Sim").astype(int)
                y_pred_u = preds[mascara_validos.to_numpy()]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{accuracy_score(y_true, y_pred_u):.4f}")
                m2.metric("Precision", f"{precision_score(y_true, y_pred_u, zero_division=0):.4f}")
                m3.metric("Recall", f"{recall_score(y_true, y_pred_u, zero_division=0):.4f}")
                m4.metric("F1-Score", f"{f1_score(y_true, y_pred_u, zero_division=0):.4f}")

                fig, ax = plt.subplots(figsize=(5, 4))
                cm = confusion_matrix(y_true, y_pred_u)
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["Pred: Não", "Pred: Sim"],
                    yticklabels=["Real: Não", "Real: Sim"],
                    ax=ax,
                )
                ax.set_title(f"Matriz de Confusión (umbral={umbral_lote:.2f})")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        csv_bytes = df_res.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Descargar predicciones (.csv)",
            data=csv_bytes,
            file_name="predicciones_violencia_sexual.csv",
            mime="text/csv",
        )