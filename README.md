<img width="11520" height="3456" alt="Banner_notebooks" src="./Assets/banner_p8.jpg" />

# EDA + Regresión + ML + Predicción + Clasificación
# Clasificación

Una aplicación web interactiva construida con **Streamlit** que utiliza un modelo de Machine Learning.

Incluye un análisis exploratorio de datos, en el que se compara ...

---

## 👥 Equipo e Integrantes

* **Integrantes:**
  * Leidy Carolina
  * Miguel López

---

## 📋 Tabla de Contenidos
1. Descripción del Proyecto
2. Estructura del Repositorio
3. Descripción del Dataset
4. Instalación y Configuración
5. Uso de la Aplicación
6. Flujo de Trabajo del Modelo
7. Mejoras Futuras

---

## 🎯 Descripción del Proyecto

Este proyecto consiste en un Análisis Exploratorio de Datos (EDA) realizado en Python sobre un conjunto de datos con **48.846 registros** y **16 variables** relacionadas con notificaciones de casos de violencia contra las mujeres registradas durante el año **2025** en municipios de Minas Gerais, Brasil (como Belo Horizonte, Ribeirão das Neves, Brumadinho, entre otros).

El proyecto abarca todo el ciclo de vida de un modelo de Ciencia de Datos:
1. **Análisis Exploratorio y Preprocesamiento:** Limpieza de datos y codificación de variables categóricas.
2. **Entrenamiento y Serialización:** Entrenamiento de un modelo de regresión y exportación de los artefactos.
3. **Despliegue Web:** Creación de una interfaz gráfica interactiva con Streamlit para realizar inferencias en tiempo real.

---

## 🗂️ Estructura del Repositorio

```
.
├── assets/                             ← agregados al proyecto
│   └── banner_p8.jpg
│         
├── Data/                               ← Dataset files
│   ├── data_2022.csv                 
│   ├── data_2023.csv
│   └── data_2025.csv
│         
├── Data_tmp/
│   └── df_EDA.parquet                  ← DataFrame con EDA aplicado
│
├── Models/                             ← Modelos entrenados
│   ├── model_clasifi.pkl
│   └── model_predi.pkl
│
├── Notebooks/
│   ├── EDA.ipynb                       ← Estudio EDA
│   ├── regressions.ipynb               ← Estudio regresion
│   ├── train_clasifi.ipynb             ← Creación modelo de clasificación
│   └── train_predi.ipynb               ← Creación modelo de predicción
│
├── Pages/                              ← Ficheros Streamlit
│   ├── classification.py                          
│   ├── config.toml
│   ├── EDA.py
│   └── home.py
│
├── .gitignore
├── README.md                           ← Dodumentacion del proyecto
└── requirements.txt                    ← Dependencias y librerias necesarias
```

---

## 📊 Descripción del Dataset

Este conjunto de datos corresponde a notificaciones de violencia y/o autolesión registradas a lo largo de todo el año 2025 (del 2025-01-01 al 2025-12-31).

Resumen Ejecutivo:

- Dimensiones: 48,846 filas × 16 columnas (48,844 valores no nulos en nu_idade_n).
- Cobertura temporal: Notificaciones entre el 2025-01-01 y el 2025-12-31 (con picos en septiembre con 4,630 registros y marzo con 4,556; y menor volumen en diciembre con 3,347).
- Edad: Media de 30.48 años (DE: 16.14), mediana de 28 años, rango de 0 a 108 años (RIC: 18 a 41 años).
- Geografía: Presencia de 845 municipios de residencia, encabezados por Belo Horizonte (4,693), Contagem (1,532), Uberlândia (1,339) y Uberaba (1,305).
- Contexto principal: Predominio de ocurrencias en Residencia (33,679 casos), 
                        - 28,434 registros de violencia física
                        - 18,585 de autolesión
                        - 11,237 de violencia psicológica
                        - 6,907 de violencia sexual.

---

## ⚙️ Instalación y Configuración

Sigue estos pasos para clonar y ejecutar el proyecto en tu entorno local:

### 1. Clonar el repositorio
```bash
git clone https://github.com/Bootcamp-DA-P3/Proyecto_VIII_LCM_MLL.git
cd .\Proyecto_VIII_LCM_MLL\
```

### 2. Crear y activar un entorno virtual (Opcional pero recomendado)
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

### 3. Instalar las dependencias
Asegúrate de tener instaladas las librerías necesarias ejecutando:
```bash
pip install -r requirements.tx
```

---

## 🚀 Uso de la Aplicación

El proyecto consta de dos pasos secuenciales para su puesta en marcha:

### Paso 1: Entrenar el modelo
Antes de abrir la interfaz web, debes generar los archivos serializados del modelo y los codificadores ejecutando uno de los scripts de entrenamiento:

| Fichero | ML |
| :--- | :--- |
| `train_clasifi.ipynb` | ML para algoritmo de clasificacion |
| `train_predi.ipynb` | ML para algoritmo de prediccion |

> **Nota:** Este comando leerá `insurance.csv`, entrenará el algoritmo y generará automáticamente `modelo_seguros.pkl` y `encoders.pkl` en la carpeta raíz.

### Paso 2: Iniciar la aplicación web en Streamlit
Una vez generados los archivos `.pkl`, lanza el servidor local de Streamlit:
```bash
streamlit run home.py
```
La aplicación se abrirá automáticamente en tu navegador predeterminado (normalmente en `http://localhost:8501`). Desde allí podrás ajustar los parámetros del cliente y pulsar **"Predecir Costes"** para obtener la estimación.

---

## 🧠 Flujo de Trabajo del Modelo

1. **Preprocesamiento:**
2. **División de Datos:**
3. **Algoritmo:**

---

## 🔮 Mejoras Futuras

* [ ] Añadir pestaña de **Análisis Exploratorio de Datos (EDA)** con gráficos interactivos en Streamlit (Plotly/Seaborn).
* [ ] Mostrar métricas de evaluación del modelo ($R^2$, MAE, RMSE) directamente en la barra lateral de la aplicación.
* [ ] Permitir la carga masiva de clientes mediante archivos `.csv` para realizar predicciones por lotes.

[ ] Completar la imputación o tratamiento definitivo de los valores faltantes en las variables categóricas (marcado como REVISAR en el paso 4.4).
[ ] Desarrollar el Análisis Bivariado y Multivariado (ej. cruce entre franjas de edad y tipos de violencia, o relación entre reincidencia y autolesiones).
[ ] Redactar las conclusiones finales basadas en las visualizaciones generadas.

---

⭐️ *Si este proyecto te ha resultado útil, no dudes en darle una estrella en GitHub.*