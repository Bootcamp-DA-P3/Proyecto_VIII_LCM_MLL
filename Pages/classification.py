from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ============================================================
# CONFIGURACIÓN
# ============================================================

st.set_page_config(
    page_title="Clasificación Violencia Física — ML",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "Models" / "model_clasifi.pkl"
DATA_PATH = BASE_DIR / "Data_tmp" / "df_EDA.parquet"

# ============================================================
# CARGA DE MODELO
# ============================================================

@st.cache_resource
def load_artifact(path: Path) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )
    return joblib.load(path)


@st.cache_data
def load_eda_sample(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path)
    return None


def split_features(features, numerical_list):
    """Separa las features en numéricas y categóricas de forma segura."""
    num = [c for c in numerical_list if c in features]
    cat = [c for c in features if c not in numerical_list]
    return num, cat

# ============================================================
# INFERENCIA
# ============================================================

def predict(pipeline, data):
    prediction = pipeline.predict(data)[0]
    if hasattr(pipeline, "predict_proba"):
        probability = pipeline.predict_proba(data)[0, 1] 
    else:
        probability = None
    return prediction, probability
    if hasattr(pipeline, "predict_proba"):
        probability = (
            pipeline.predict_proba(data)
            .max()
        )

    return prediction, probability


if not MODEL_PATH.exists():
    st.error(f"No se encontró el artefacto en `{MODEL_PATH}`")
    st.markdown("""
    Para generar el archivo necesario, ejecuta la celda de exportación en tu notebook.
    El archivo debe guardarse como `model_clasifi.pkl` dentro de la carpeta `Models/`.
    
    **Ejemplo de código en el Notebook:**
    ```python
    import joblib
    from pathlib import Path
    
    # Guardar pipeline y metadatos
    artifact = {
        "pipeline": pipeline_final,
        "features": features,
        "metrics": metrics_dict,
        "categories": categories_dict,
        "top_municipios": top_municipios_list
    }
    
    Path("Models").mkdir(exist_ok=True)
    joblib.dump(artifact, "Models/model_clasifi.pkl")
    ```
    """)
    st.stop()

artifact = load_artifact(MODEL_PATH)
pipeline = artifact["pipeline"]
features = artifact["features"]
metrics = artifact.get("metrics", {})
categories = artifact.get("categories", {})
top_municipios = artifact.get("top_municipios", [])

df_eda = load_eda_sample(DATA_PATH)

# ============================================================
# VALIDACIÓN DE DATOS
# ============================================================

missing_cols = [c for c in features if c not in df_eda.columns]
if missing_cols:
    st.error(f"⚠️ Error de integridad: El dataset EDA no contiene las columnas que el modelo espera: {missing_cols}")
    st.stop()

# ============================================================
# APP
# ============================================================

st.title("Clasificación Violencia Física")
st.caption(
    "Visualización de resultados del modelo exportado (`model_clasifi.pkl`) y simulador interactivo de predicción."
    )

# --- Pestañas principales ---
tab_resumen, tab_simulador, tab_datos, gráfico = st.tabs([
    "📈 Rendimiento y Modelo",
    "🔮 Simulador de Predicción",
    "🗂️ Contexto y Categorías",
    "🗂️ Gráfico de Comparativa de Modelos",
])

with tab_resumen:
    st.subheader("Métricas principales en conjunto de prueba")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC-AUC (Random Forest)", f"{metrics.get('roc_auc', 'N/D')}")
    col2.metric("Accuracy (Random Forest)", f"{metrics.get('accuracy', 'N/D')}")
    col3.metric("Precision (Clase 1)", f"{metrics.get('precision', 'N/D')}")
    col4.metric("Recall (Clase 1)", f"{metrics.get('recall', 'N/D')}")

    st.markdown("---")
    
    # --- Matriz de Confusión Numérica ---
    
    st.markdown("---")
    st.subheader("Importancia de variables (Random Forest)")

    try:
        prep = pipeline.named_steps["prep"]
        rf_model = pipeline.named_steps["model"]
        feature_names = prep.get_feature_names_out()
        importances = rf_model.feature_importances_

        imp_df = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1])
        ax.set_xlabel("Importancia")
        ax.set_title("Top 15 características más influyentes")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    except Exception as e:
        st.info(f"No se pudo extraer la importancia de características automáticamente: {e}")

    with st.expander("Notas metodológicas del estudio"):
        st.markdown(
            """
            - **Variable objetivo (`Violencia_fisica`):** Filtrada a `"Sim"` (1) y `"Não"` (0).
            - **Preprocesamiento:** Mediana para variables numéricas; imputación constante `"Desconhecido"` + `OneHotEncoder(handle_unknown="ignore")` para categóricas.
            - **Prevención de Data Leakage:** Se excluyen variables de violencia psicológica o sexual como predictores directos del riesgo de violencia física.
            """
        )

with tab_simulador:
    st.subheader("Simulación de caso")
    st.write("Ajusta los valores de entrada para obtener la probabilidad estimada por el pipeline.")

    num_cols, cat_cols = split_features(features, ["Edad_N", "Mes_notificación"])

    input_data: dict[str, object] = {}

    c_num1, c_num2 = st.columns(2)
    with c_num1:
        edad_default = float(df_eda["Edad_N"].median()) if df_eda is not None and "Edad_N" in df_eda else 25.0
        input_data["Edad_N"] = st.number_input("Edad_N", min_value=0.0, max_value=120.0, value=edad_default, step=1.0)
    with c_num2:
        input_data["Mes_notificación"] = st.slider("Mes_notificación", min_value=1, max_value=12, value=9)

    st.markdown("**Variables categóricas**")
    cols_grid = st.columns(3)
    for idx, col in enumerate(cat_cols):
        opts = categories.get(col, ["Desconhecido"])
        # Asegura una opción segura por defecto
        default_idx = 0
        if "Ignorado" in opts:
            default_idx = opts.index("Ignorado")
        elif "Desconhecido" in opts:
            default_idx = opts.index("Desconhecido")

        with cols_grid[idx % 3]:
            input_data[col] = st.selectbox(f"{col}", options=opts, index=default_idx)

    if st.button("Calcular predicción", type="primary"):
        row_df = pd.DataFrame([input_data])[features]
        pred_class = int(pipeline.predict(row_df)[0])
        pred_proba = float(pipeline.predict_proba(row_df)[0, 1])

        st.markdown("---")
        r1, r2 = st.columns(2)
        etiqueta = "Sim (Clase 1)" if pred_class == 1 else "Não (Clase 0)"
        r1.metric("Predicción", etiqueta)
        r2.metric("Probabilidad de Violencia Física ('Sim')", f"{pred_proba:.2%}")

with tab_datos:
    st.subheader("Top 10 municipios por residencia (exportados en el artefacto)")
    if top_municipios:
        st.table(pd.DataFrame({"Top Residencia": top_municipios}))
    else:
        st.info("No hay lista de `top_municipios` en el artefacto.")

    if df_eda is not None:
        st.markdown("---")
        st.subheader("Muestra del dataset EDA (`df_EDA.parquet`)")
        st.dataframe(df_eda.head(20), use_container_width=True)

with gráfico:
    st.subheader("pagina de prueba")
    
    try:
        target_col = "Violencia_fisica"
        df_model = df_eda[df_eda[target_col].isin(["Sim", "Não"])].copy()
        y = (df_model[target_col] == "Sim").astype(int)

        feature_cols = features

        X = df_model[feature_cols]

        num_cols, cat_cols = split_features(feature_cols, ["Edad_N", "Mes_notificación"])

        # Preprocesador
        preprocessor = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Desconhecido")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols)
        ])

        # 5. Dividimos los datos en entrenamiento y prueba
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # 6. Comparativa de modelos
        modelos = {
            "Regresión Logística": Pipeline([
                ("prep", preprocessor),
                ("model", LogisticRegression(max_iter=10000))
            ]),
            "Random Forest": Pipeline([
                ("prep", preprocessor),
                ("model", RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1
                ))
                    ])
            }

        fig1, ax1 = plt.subplots(figsize=(8, 6))
        best_pipeline = None # Inicializamos
        for nombre, pipe in modelos.items():
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)

            print(f"--- {nombre} (ROC-AUC: {auc:.4f}) ---")
            print(classification_report(y_test, y_pred))

            fpr, tpr, _ = roc_curve(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")

            # Guardamos el pipeline de Random Forest para la matriz de confusión

            if nombre == "Random Forest":
                best_pipeline = pipe

                # ... dentro del loop
        ax1.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")
        
        # ... después del loop
        ax1.plot([0, 1], [0, 1], "k--")
        ax1.set_title("Curva ROC Comparativa")
        ax1.set_xlabel("Tasa de Falsos Positivos")
        ax1.set_ylabel("Tasa de Verdaderos Positivos")
        ax1.legend()
        st.pyplot(fig1)
        plt.close(fig1)
        st.pyplot(fig1)
        plt.close()

        # Matriz de Confusión
        
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay.from_estimator(
            best_pipeline, X_test, y_test,
            display_labels=["Não", "Sim"],
            cmap="Blues",
            ax=ax2
        )
        ax2.set_title("Matriz de Confusión - Random Forest")
        st.pyplot(fig2)
        plt.close(fig2)
    except Exception as e:
        st.error(f"Error al generar las gráficas: {e}")