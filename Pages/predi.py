import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración general de la página
st.set_page_config(
    page_title="Modelos de predicción - Violencia sexual",
    page_icon="📊",
    layout="wide",
)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# --- Interfaz principal ---
st.title("Modelos de Predicción")
st.markdown(
    "Machine Learning - Predicción"
)