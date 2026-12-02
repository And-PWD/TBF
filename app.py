
# =====================================================================
# 1. LIBRERÍAS
# =====================================================================
import joblib
import pandas as pd
import streamlit as st

# =====================================================================
# 2. TEXTOS: PERSONALIZACIÓN DE LA APLICACIÓN
# =====================================================================
TITULO = "Analítica Predictiva | Distribuidora Inteligente"
DESCRIPCION = "Ingrese los datos del producto para obtener una estimación mediante el modelo de Machine Learning."
RESULTADO = "Resultado estimado del modelo"
SI_SUPERA = "Revisar el resultado con el área comercial"
NO_SUPERA = "Continuar con la planificación habitual"

ETIQUETAS = {
    "Quantity": "Cantidad de unidades",
    "Country": "País de procedencia"
}

OPCIONES = {}
GRUPOS = {}

AVISO = "Prototipo académico. El modelo actual no predice ventas semanales."

# =====================================================================
# 3. CONFIGURACIÓN DE LA PÁGINA
# =====================================================================
st.set_page_config(page_title=TITULO, page_icon="📦")
st.title(TITULO)
st.write(DESCRIPCION)

# =====================================================================
# 4. CARGAR EL MODELO ENTRENADO
# =====================================================================
@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")

paquete = cargar_paquete()
modelo = paquete["modelo"]
TIPO = paquete.get("tipo", "regresion")

# =====================================================================
# 5. IDENTIFICAR LAS VARIABLES DEL MODELO
# =====================================================================
COLUMNAS = paquete.get("columnas", modelo.feature_names_in_.tolist())
PISTAS = paquete.get("pistas", ["Quantity", "Country"])

# Identifica los países disponibles en el modelo entrenado.
PAISES = [
    columna.replace("Country_", "")
    for columna in COLUMNAS
    if columna.startswith("Country_")
]

# =====================================================================
# 6. FORMULARIO PARA INGRESAR LOS DATOS
# =====================================================================
st.subheader("Datos del producto")

with st.form("formulario_prediccion"):
    valores = {}

    for pista in PISTAS:
        texto = ETIQUETAS.get(pista, pista)

        if pista == "Quantity":
            valores[pista] = st.number_input(
                texto, min_value=0, value=1, step=1
            )

        elif pista == "Country":
            valores[pista] = st.selectbox(
                texto, PAISES
            )

    enviar = st.form_submit_button("Calcular estimación")

# =====================================================================
# 7. REALIZAR LA PREDICCIÓN
# =====================================================================
if enviar:
    # Convierte los datos ingresados en una tabla.
    caso = pd.get_dummies(
        pd.DataFrame([valores]), dtype=int
    )

    # Ordena las columnas como las recibió el modelo al entrenarse.
    caso = caso.reindex(columns=COLUMNAS, fill_value=0)

    # Calcula el resultado utilizando el modelo de regresión.
    if TIPO == "regresion":
        resultado = float(modelo.predict(caso)[0])

        st.subheader("Resultado de la estimación")
        st.metric(RESULTADO, f"{resultado:,.2f}")

    else:
        st.error("El tipo de modelo no corresponde a esta aplicación.")

    # Muestra una advertencia sobre el alcance del modelo.
    st.caption(AVISO)
