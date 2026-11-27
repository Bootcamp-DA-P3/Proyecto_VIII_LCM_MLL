import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Clasificación ML - Violencia contra la Mujer (SES 2025)",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_artifact(path="modelo_clasifi.pkl"):
    return joblib.load(path)

artifact = load_artifact()
model = artifact["pipeline"]
categories = artifact["categories"]
metrics = artifact["metrics"]

# Sidebar con información del modelo
with st.sidebar:
    st.header("Información del Modelo")
    st.write("**Algoritmo:** Random Forest Classifier")
    st.write("**Variable Objetivo:** `Violencia_fisica` (Sim / Não)")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    col_m2.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.divider()
    st.caption("Modelo entrenado con datos SES 2025 (46.508 registros válidos).")

st.title("📊 Sistema de Clasificación: Perfil de Violencia Física")

tab1, tab2 = st.tabs(["🔍 Predicción Individual", "📁 Predicción por Lotes (CSV)"])

# --- PESTAÑA 1: PREDICCIÓN INDIVIDUAL ---
with tab1:
    st.subheader("Introduce las características del registro")

    with st.form("form_prediccion"):
        c1, c2, c3 = st.columns(3)

        with c1:
            Edad_N = st.number_input("Edad de la víctima", min_value=0.0, max_value=110.0, value=28.0, step=1.0)
            Mes_notificación = st.slider("Mes de notificación", min_value=1, max_value=12, value=9)
            Raza = st.selectbox("Raza / Color", categories["Raza"])
            Residencia = st.selectbox("Municipio de residencia", categories["Residencia"])

        with c2:
            Lugar_suceso = st.selectbox("Lugar de ocurrencia", categories["Lugar_suceso"])
            Más_veces = st.selectbox("¿Ocurrió otras veces?", categories["Más_veces"])
            Autolesiones = st.selectbox("¿Lesión autoprovocada?", categories["Autolesiones"])
            Involucrados = st.selectbox("Número de involucrados", categories["Involucrados"])

        with c3:
            sexo_autor = st.selectbox("Sexo del autor", categories["sexo_autor"])
            Orientación_sexual = st.selectbox("Orientación sexual", categories["Orientación_sexual"])
            Identidad = st.selectbox("Identidad de género", categories["Identidad"])

        submitted = st.form_submit_button("Calcular Clasificación", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([{
            "Edad_N": Edad_N,
            "Mes_notificación": Mes_notificación,
            "Raza": Raza,
            "Residencia": Residencia,
            "Lugar_suceso": Lugar_suceso,
            "Más_veces": Más_veces,
            "Autolesiones": Autolesiones,
            "Involucrados": Involucrados,
            "sexo_autor": sexo_autor,
            "Orientación_sexual": Orientación_sexual,
            "Identidad": Identidad
        }])

        pred = model.predict(input_data)[0]
        proba_sim = model.predict_proba(input_data)[0][1]

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric("Probabilidad de Violencia Física ('Sim')", f"{proba_sim:.1%}")
            st.progress(float(proba_sim))

        with res_col2:
            if pred == 1:
                st.error("### Resultado: **Sim** (Alta probabilidad de violencia física)")
                st.write("El perfil introducido coincide con patrones asociados a notificación de violencia física.")
            else:
                st.success("### Resultado: **Não** (Baja probabilidad de violencia física)")
                st.write("El perfil introducido no presenta patrones predominantes de violencia física.")

# --- PESTAÑA 2: PREDICCIÓN POR LOTES ---
with tab2:
    st.subheader("Sube un archivo CSV para clasificar múltiples registros")
    st.write("El archivo debe usar `;` como separador y mantener la estructura del dataset original.")

    uploaded_file = st.file_uploader("Selecciona tu archivo CSV", type=["csv"])

    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file, sep=";", encoding="utf-8")
        df_batch["Edad_N"] = pd.to_numeric(df_batch["Edad_N"].astype(str).str.replace(",", "."), errors="coerce")
        df_batch["Mes_notificación"] = pd.to_datetime(df_batch["dt_notific"], errors="coerce")
        df_batch["Mes_notificación"] = df_batch["Mes_notificación"].dt.month
        df_batch["municipio_grupo"] = df_batch["id_mn_resi"].apply(
            lambda x: x if x in artifact["top_municipios"] else "Outros"
        )

        X_batch = df_batch[artifact["features"]]
        df_batch["Prediccion_viol_fisic"] = ["Sim" if p == 1 else "Não" for p in model.predict(X_batch)]
        df_batch["Probabilidad_Sim"] = model.predict_proba(X_batch)[:, 1].round(4)

        st.dataframe(df_batch[["dt_notific", "idade", "local_ocor", "autor_sexo", "Prediccion_viol_fisic", "Probabilidad_Sim"]].head(20))

        csv_out = df_batch.to_csv(index=False, sep=";").encode("utf-8")
        st.download_button(
            label="📥 Descargar resultados en CSV",
            data=csv_out,
            file_name="predicciones_violencia.csv",
            mime="text/csv"
        )