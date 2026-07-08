import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# Configuración inicial de la página web
st.set_page_config(page_title="Mitigación de Deudas Incobrables - UTP", layout="wide")

st.title("Dashboard de Monitoreo: Detección Temprana de Prestatarios de Alto Riesgo")
st.markdown("### **Problema de Investigación:** ¿Quiénes son los prestatarios de alto riesgo que acechan? (Análisis de Historial de Impagos y Malos Hábitos)")

@st.cache_data
def load_data():
    df = pd.read_csv('Loan.csv')
    # Inyección geográfica simulada para distritos de Panamá
    distritos = ["Panamá", "San Miguelito", "Arraiján", "La Chorrera", "David", "Santiago", "Chitré", "Penonomé", "Colón", "Las Tablas"]
    np.random.seed(42)
    indices = np.random.choice(len(distritos), size=len(df))
    df['Distrito'] = [distritos[i] for i in indices]
    
    # Coordenadas aproximadas de los distritos
    coords = {
        "Panamá": (8.9833, -79.5167), "San Miguelito": (9.0333, -79.5000), "Arraiján": (8.9500, -79.6500),
        "La Chorrera": (8.8833, -79.7833), "David": (8.4333, -82.4333), "Santiago": (8.1000, -80.9667),
        "Chitré": (7.9611, -80.4294), "Penonomé": (8.5167, -80.3500), "Colón": (9.3544, -79.9014), "Las Tablas": (7.7667, -80.2833)
    }
    df['lat'] = df['Distrito'].map(lambda x: coords[x][0])
    df['lon'] = df['Distrito'].map(lambda x: coords[x][1])
    return df

df = load_data()

@st.cache_resource
def train_model(dataframe):
    # Variables críticas del backend para el modelo predictivo
    features = ['PreviousLoanDefaults', 'BankruptcyHistory', 'NumberOfCreditInquiries', 'CreditCardUtilizationRate', 'CreditScore', 'AnnualIncome']
    X = dataframe[features]
    y = dataframe['RiskScore']
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model

model_rf = train_model(df)


# DICIONARIO GLOBAL DE TRADUCCIÓN PARA LOS EJES Y LEYENDAS
traductor_ejes = {
    "RiskScore": "Índice de Riesgo Estimado (0 a 100 pts)",
    "NumberOfCreditInquiries": "Cantidad de Consultas Crediticias Recientes",
    "CreditCardUtilizationRate": "Tasa de Uso del Límite de Crédito (0.0 a 1.0)",
    "LoanPurpose": "Propósito o Destino del Préstamo solicitado",
    "PreviousLoanDefaults": "Cantidad Promedio de Impagos Registrados",
    "Decisión del Sistema": "Decisión del Sistema"
}


# BARRA LATERAL
st.sidebar.header(" Filtros de Alerta Temprana")
filtro_defaults = st.sidebar.selectbox("1. Historial de Impagos Previos:", ['Todos', 'Con Impagos (>=1)', 'Sin Impagos (0)'])
filtro_bancarrota = st.sidebar.selectbox("2. Historial de Bancarrota:", ['Todos', 'Con Historial (1)', 'Sin Historial (0)'])

# Aplicación reactiva de los filtros sobre los datos
df_f = df.copy()
if filtro_defaults == 'Con Impagos (>=1)':
    df_f = df_f[df_f['PreviousLoanDefaults'] >= 1]
elif filtro_defaults == 'Sin Impagos (0)':
    df_f = df_f[df_f['PreviousLoanDefaults'] == 0]

if filtro_bancarrota == 'Con Historial (1)':
    df_f = df_f[df_f['BankruptcyHistory'] == 1]
elif filtro_bancarrota == 'Sin Historial (0)':
    df_f = df_f[df_f['BankruptcyHistory'] == 0]

# Mapeos de traducción de texto internos para que los gráficos salgan impecables
df_f['Decisión del Sistema'] = df_f['LoanApproved'].map({0: 'Rechazado (Alto Riesgo)', 1: 'Aprobado (Bajo Riesgo)'})
df_f['Propósito_Es'] = df_f['LoanPurpose'].replace({
    'Auto': 'Auto / Vehículo',
    'Debt Consolidation': 'Consolidación de Deudas',
    'Education': 'Educación / Estudios',
    'Home': 'Vivienda / Hogar',
    'Other': 'Otros Propósitos'
})

# KPIs Dinámicos de la parte superior
k1, k2, k3 = st.columns(3)
k1.metric("Casos bajo perfil analizado", f"{len(df_f):,}")
k2.metric("Puntaje de Riesgo Promedio", f"{df_f['RiskScore'].mean():,.1f} pts")
k3.metric("Deudas que Acechan (Monto Total)", f"${df_f['LoanAmount'].sum():,.2f}")


# 4 GRÁFICAS ESTADÍSTICAS 
st.markdown("---")
st.subheader(" Análisis Estadístico Colectivo de Malos Hábitos Financieros")
col1, col2 = st.columns(2)

with col1:
    # Gráfica 1: Boxplot Traducido
    fig1 = px.box(
        df_f, x="NumberOfCreditInquiries", y="RiskScore", color="NumberOfCreditInquiries",
        labels=traductor_ejes,
        title="1. Impacto de Consultas Crediticias Excesivas sobre el Risk Score", 
        color_discrete_sequence=px.colors.sequential.Reds
    )
    fig1.update_layout(legend_title_text="Consultas")
    st.plotly_chart(fig1, use_container_width=True)

    # Gráfica 2: Scatter Plot Traducido y Semafórico
    fig2 = px.scatter(
        df_f.sample(min(1000, len(df_f))), x="CreditCardUtilizationRate", y="RiskScore", color="Decisión del Sistema",
        labels=traductor_ejes,
        title="2. Correlación: Tasa de Utilización de Crédito vs Nivel de Riesgo",
        color_discrete_map={'Rechazado (Alto Riesgo)': '#d9534f', 'Aprobado (Bajo Riesgo)': '#5cb85c'}
    )
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    # Gráfica 3: Barras Traducido con Categorías en Español
    df_def_purp = df_f.groupby('Propósito_Es', as_index=False)['PreviousLoanDefaults'].mean()
    fig3 = px.bar(
        df_def_purp, x='Propósito_Es', y='PreviousLoanDefaults', color='PreviousLoanDefaults',
        labels={
            "Propósito_Es": "Propósito o Destino del Préstamo solicitado",
            "PreviousLoanDefaults": "Cantidad Promedio de Impagos Registrados"
        },
        title="3. Promedio de Impagos Previos por Propósito del Crédito", 
        color_continuous_scale="Oranges"
    )
    fig3.update_layout(coloraxis_showscale=False) # Remueve barra lateral de escala innecesaria
    st.plotly_chart(fig3, use_container_width=True)

    # Gráfica 4: Dona con Leyenda(Aprobado / Rechazado)
    fig4 = px.pie(
        df_f, names='Decisión del Sistema', hole=0.4, 
        title="4. Proporción de Aprobación en el Grupo Filtrado",
        color='Decisión del Sistema',
        color_discrete_map={'Rechazado (Alto Riesgo)': '#d9534f', 'Aprobado (Bajo Riesgo)': '#5cb85c'}
    )
    st.plotly_chart(fig4, use_container_width=True)

# MAPA GEOGRÁFICO DE PANAMÁ POR DISTRITOS
st.markdown("---")
st.subheader("🗺️ Concentración Geográfica de Prestatarios de Alto Riesgo por Distritos")
df_mapa = df_f.groupby(['Distrito', 'lat', 'lon']).agg(
    Alertas=('RiskScore', 'count'), Riesgo_Promedio=('RiskScore', 'mean')
).reset_index()

fig_map = px.scatter_mapbox(
    df_mapa, lat="lat", lon="lon", size="Alertas", color="Riesgo_Promedio",
    hover_name="Distrito", color_continuous_scale="YlOrRd", size_max=35, zoom=7.2, height=450,
    labels={
        "Riesgo_Promedio": "Riesgo Promedio",
        "Alertas": "Cantidad de Alertas"
    },
    hover_data={"lat": False, "lon": False, "Riesgo_Promedio": ":.1f", "Alertas": True},
    title="Zonas de Alerta: Distribución de Perfiles de Riesgo en la República de Panamá"
)
fig_map.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":40,"l":0,"b":0})
st.plotly_chart(fig_map, use_container_width=True)

# SIMULADOR PREVENTIVO CONTRA IMPAGOS (EVALUACIÓN EN VIVO)
st.markdown("---")
st.subheader("🤖 Simulador de Admisión Preventiva (Evaluación de Malos Hábitos)")
st.write("Modifique los valores de comportamiento del prestatario para medir de inmediato el riesgo de deudas incobrables:")

m1, m2, m3 = st.columns(3)
with m1:
    in_defaults = st.number_input("Impagos de Préstamos Previos:", 0, 10, 1)
    in_bankruptcy = st.selectbox("Historial de Bancarrotas Recientes (0=No, 1=Sí):", [0, 1], index=0)
with m2:
    in_inquiries = st.slider("Consultas de Crédito Recientes (Inquiries):", 0, 15, 4)
    in_utilization = st.slider("Tasa de Uso de Tarjeta de Crédito (0.0 a 1.0):", 0.0, 1.0, 0.50, step=0.05)
with m3:
    in_score = st.slider("Score de Crédito Actual (CreditScore):", 300, 850, 580)
    in_income = st.number_input("Ingreso Anual del Solicitante ($):", 5000, 300000, 25000, step=2500)

# Generar DataFrame idéntico a las variables de entrenamiento para alimentar al modelo de Machine Learning
input_data = pd.DataFrame([{'PreviousLoanDefaults': in_defaults, 'BankruptcyHistory': in_bankruptcy,
                            'NumberOfCreditInquiries': in_inquiries, 'CreditCardUtilizationRate': in_utilization,
                            'CreditScore': in_score, 'AnnualIncome': in_income}])
pred_risk = model_rf.predict(input_data)[0]

res1, res2 = st.columns(2)
with res1:
    st.metric("Índice de Riesgo Estimado:", f"{pred_risk:.1f} / 100")
    if pred_risk >= 65:
        st.error("🚨 ALERTA CRÍTICA: Prestatario que acecha con alta probabilidad de deudas incobrables.")
    elif pred_risk >= 45:
        st.warning("⚠️ ADVERTENCIA: Comportamiento irregular detectado. Riesgo moderado.")
    else:
        st.success("🟢 PERFIL SEGURO: Historial financiero estable dentro de los parámetros admitidos.")

with res2:
    fig_g = go.Figure(go.Indicator(
        mode="gauge+number", value=pred_risk, title={'text': "Severidad del Riesgo del Historial"},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#34495e"},
               'steps': [{'range': [0, 45], 'color': "#2ecc71"},
                         {'range': [45, 65], 'color': "#f1c40f"}, 
                         {'range': [65, 100], 'color': "#e74c3c"}]})) 
    fig_g.update_layout(height=220, margin={"r":10,"t":40,"l":10,"b":10})
    st.plotly_chart(fig_g, use_container_width=True)