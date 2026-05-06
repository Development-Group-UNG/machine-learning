import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Dados
dados = {
    "tamanho": [50, 60, 80, 100, 120],
    "quartos": [1, 2, 2, 3, 3],
    "preco": [150000, 180000, 250000, 300000, 350000]
}
df = pd.DataFrame(dados)

X = df[["tamanho", "quartos"]]
y = df["preco"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Frontend
st.title(" Aula de ML - Previsão de Preço de Imóveis")

tamanho = st.number_input("Digite o tamanho (m²):", min_value=20, max_value=300)
quartos = st.number_input("Digite o número de quartos:", min_value=1, max_value=10)

if st.button("Prever preço"):
    previsao = modelo.predict([[tamanho, quartos]])
    st.write(f"Valor previsto: R$ {previsao[0]:,.2f}")