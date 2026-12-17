# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 3: ENTRENAMIENTO Y EVALUACION
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

TABLAS.mkdir(parents=True, exist_ok=True)

SEMILLA = 42

NUMERICAS = [
    "P104",
    "P104A"
]

CATEGORICAS = [
    "P101",
    "P102",
    "P103",
    "P103A",
    "P105A",
    "P110",
    "P111A",
    "P1121",
    "P112A"
]

print("=" * 65)
print("ETAPA 3: ENTRENAMIENTO Y EVALUACION")
print("=" * 65)

# 2. CARGAR DATOS

tipos = {
    columna: str
    for columna in CATEGORICAS
}

X_train = pd.read_csv(
    DATOS / "X_train.csv",
    dtype=tipos
)

X_test = pd.read_csv(
    DATOS / "X_test.csv",
    dtype=tipos
)

y_train = pd.read_csv(
    DATOS / "y_train.csv"
).iloc[:, 0].astype(int)

y_test = pd.read_csv(
    DATOS / "y_test.csv"
).iloc[:, 0].astype(int)

print("\nDATOS CARGADOS")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

# 3. PREPROCESAMIENTO NUMERICO

pipeline_numerico = Pipeline([
    (
        "imputacion",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    )
])

# 4. PREPROCESAMIENTO CATEGORICO

pipeline_categorico = Pipeline([
    (
        "imputacion",
        SimpleImputer(
            strategy="constant",
            fill_value="SIN_DATO"
        )
    ),
    (
        "codificacion",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

# 5. TRANSFORMADOR

preprocesador = ColumnTransformer([
    (
        "numericas",
        pipeline_numerico,
        NUMERICAS
    ),
    (
        "categoricas",
        pipeline_categorico,
        CATEGORICAS
    )
])

# 6. RANDOM FOREST

random_forest = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=SEMILLA,
    n_jobs=-1
)

# 7. PIPELINE COMPLETO

modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("clasificador", random_forest)
])

# 8. ENTRENAMIENTO

print("\nENTRENANDO RANDOM FOREST...")

modelo.fit(X_train, y_train)

print("Modelo entrenado correctamente.")

# 9. MODELO DE REFERENCIA

referencia = DummyClassifier(
    strategy="most_frequent"
)

referencia.fit(X_train, y_train)

# 10. FUNCION DE EVALUACION

def evaluar(nombre, estimador):

    pred = estimador.predict(X_test)

    probabilidades = estimador.predict_proba(X_test)

    indice_clase_0 = list(
        estimador.classes_
    ).index(0)

    prob_sin_internet = probabilidades[
        :, indice_clase_0
    ]

    y_sin_internet = (
        y_test == 0
    ).astype(int)

    return {
        "Modelo": nombre,

        "Accuracy": accuracy_score(
            y_test, pred
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, pred
        ),

        "Precision_sin_internet": precision_score(
            y_test,
            pred,
            pos_label=0,
            zero_division=0
        ),

        "Recall_sin_internet": recall_score(
            y_test,
            pred,
            pos_label=0,
            zero_division=0
        ),

        "F1_sin_internet": f1_score(
            y_test,
            pred,
            pos_label=0,
            zero_division=0
        ),

        "F1_macro": f1_score(
            y_test,
            pred,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_sin_internet,
            prob_sin_internet
        ),

        "Average_Precision": average_precision_score(
            y_sin_internet,
            prob_sin_internet
        )
    }

# 11. COMPARACION DE MODELOS

metricas = pd.DataFrame([
    evaluar("Modelo de referencia", referencia),
    evaluar("Random Forest", modelo)
])

print("\nRESULTADOS DE EVALUACION")

print(
    metricas.round(4).to_string(
        index=False
    )
)

# 12. PREDICCIONES RANDOM FOREST

predicciones = modelo.predict(X_test)

probabilidades = modelo.predict_proba(X_test)

indice_clase_1 = list(
    modelo.classes_
).index(1)

# 13. MATRIZ DE CONFUSION

matriz = confusion_matrix(
    y_test,
    predicciones,
    labels=[0, 1]
)

print("\nMATRIZ DE CONFUSION")
print(matriz)

matriz_df = pd.DataFrame(
    matriz,
    index=[
        "Real_sin_internet",
        "Real_con_internet"
    ],
    columns=[
        "Predicho_sin_internet",
        "Predicho_con_internet"
    ]
)

# 14. INFORME DE CLASIFICACION

reporte = classification_report(
    y_test,
    predicciones,
    labels=[0, 1],
    target_names=[
        "Sin Internet",
        "Con Internet"
    ],
    zero_division=0,
    output_dict=True
)

reporte_df = pd.DataFrame(
    reporte
).transpose()

# 15. GUARDAR MODELO

joblib.dump(
    modelo,
    DATOS / "modelo_random_forest.joblib"
)

# 16. GUARDAR RESULTADOS

metricas.to_csv(
    TABLAS / "evaluacion_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

matriz_df.to_csv(
    TABLAS / "matriz_confusion.csv",
    encoding="utf-8-sig"
)

reporte_df.to_csv(
    TABLAS / "reporte_clasificacion.csv",
    encoding="utf-8-sig"
)

pd.DataFrame({
    "Real": y_test.to_numpy(),
    "Predicho": predicciones,
    "Probabilidad_Internet":
        probabilidades[:, indice_clase_1]
}).to_csv(
    DATOS / "predicciones.csv",
    index=False
)

# 17. VARIABLES TRANSFORMADAS

nombres = modelo.named_steps[
    "preprocesamiento"
].get_feature_names_out()

print("\nVariables originales:", X_train.shape[1])
print("Variables transformadas:", len(nombres))

# 18. FINALIZACION

print("\n" + "=" * 65)
print("ENTRENAMIENTO FINALIZADO CORRECTAMENTE")
print("=" * 65)

print("\nArchivos generados:")
print("- modelo_random_forest.joblib")
print("- evaluacion_modelos.csv")
print("- matriz_confusion.csv")
print("- reporte_clasificacion.csv")
print("- predicciones.csv")