!pip install streamlit
import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de Temperatura en México ''')
st.image("imgentemp.jpg", caption="Predicción basada en ciudad, año y mes")

st.header('Datos para la predicción')

def user_input_features():
    Ciudad = st.number_input('Ciudad (Acapulco=0, Acuña=1, Aguascalientes=2):', min_value=0, max_value=2, value=0, step=1)
    Anio = st.number_input('Año:', min_value=1843, max_value=2013, value=2000, step=1)
    Mes = st.number_input('Mes (1-12):', min_value=1, max_value=12, value=6, step=1)

    user_input_data = {
        'City': Ciudad,
        'year': Anio,
        'month': Mes,
    }

    features = pd.DataFrame(user_input_data, index=[0])
    return features

df = user_input_features()
prediccion = 0

datos = pd.read_csv('Temperaturas_Mexico.csv')

X = datos[['City', 'year', 'month']]
y = datos['AverageTemperature']

from sklearn.linear_model import LinearRegression
modelo = LinearRegression()
modelo.fit(X, y)

b0 = modelo.intercept_
b1 = modelo.coef_

prediccion = b0 + b1[0]*df['City'] + b1[1]*df['year'] + b1[2]*df['month']

st.subheader('Resultado de la predicción')
st.write('La temperatura promedio predicha es: ', round(prediccion[0], 2), '°C')
