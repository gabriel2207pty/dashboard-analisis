
# PROYECTO FINAL - UNIVERSIDAD TECNOLÓGICA DE PANAMÁ
# ENFOQUE: ¿Quiénes son los prestatarios de alto riesgo que acechan?

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score

print("📥 Cargando datos orientados al perfilamiento de riesgo...")
df = pd.read_csv('Loan.csv')

# --- PREPROCESAMIENTO CLAVE PARA EL HISTORIAL DE RIESGO ---
df_prep = df.drop(columns=['ApplicationDate']).copy()

# Codificar variables categóricas de comportamiento y perfil
for col in ['EmploymentStatus', 'MaritalStatus', 'HomeOwnershipStatus', 'LoanPurpose']:
    if col in df_prep.columns:
        df_prep[col] = LabelEncoder().fit_transform(df_prep[col].astype(str))

# Mapear nivel de educación de manera jerárquica
edu_map = {'High School': 0, 'Associate': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
df_prep['EducationLevel'] = df_prep['EducationLevel'].map(edu_map).fillna(2)

# Rellenar valores faltantes (evitar NaN en SVR)
df_prep = df_prep.fillna(df_prep.median(numeric_only=True))

# --- VARIABLES ENFOCADAS EN EL PROBLEMA DE INVESTIGACIÓN ---
# Nos enfocamos en variables de comportamiento: Historial de Impagos, Bancarrotas, Historial de Pagos, Consultas de Crédito, etc.
X = df_prep.drop(columns=['LoanApproved', 'RiskScore'])
y_clf = df_prep['LoanApproved']
y_reg = df_prep['RiskScore']

# --- A. CLASIFICACIÓN (Detección preventiva de aprobación) ---
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train_c, y_train_c)
print("\n --- ENFOQUE A: CLASIFICACIÓN DE SOLICITUDES ---")
print(f"Exactitud en Prueba: {accuracy_score(y_test_c, clf.predict(X_test_c)):.4f}")

# --- B. REGRESIÓN DE RIESGO (Identificación de Malos Hábitos) ---
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_r_scaled = scaler.fit_transform(X_train_r)
X_test_r_scaled = scaler.transform(X_test_r)

print("\n --- ENFOQUE B: MODELADO Y PREDICCIÓN DE RISK SCORE ---")
# Random Forest para obtener importancia de características de riesgo
rf_reg = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
rf_reg.fit(X_train_r, y_train_r)
print(f"Random Forest Regressor R²: {r2_score(y_test_r, rf_reg.predict(X_test_r)):.4f}")

# SVR Estricto
svr_reg = SVR(kernel='rbf', C=1.0)
svr_reg.fit(X_train_r_scaled[:2000], y_train_r.iloc[:2000])
print(f"Support Vector Regressor R²: {r2_score(y_test_r[:1000], svr_reg.predict(X_test_r_scaled[:1000])):.4f}")

# --- REVELAR LOS FACTORES QUE ACECHAN (IMPORTANCIA DE VARIABLES) ---
print("\n --- ANALÍTICA DE RIESGO: FACTORES QUE ACECHAN AL PRESTAMISTA ---")
importances = rf_reg.feature_importances_
feat_importances = pd.Series(importances, index=X.columns).sort_values(ascending=False)
print("Top 5 características que detonan el Alto Riesgo:")
print(feat_importances.head(5))
