import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración general de la página
st.set_page_config(
    page_title="Configuración - Violencia sexual",
    page_icon="📊",
    layout="wide",
)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# --- Interfaz principal ---
st.title("Configuración")