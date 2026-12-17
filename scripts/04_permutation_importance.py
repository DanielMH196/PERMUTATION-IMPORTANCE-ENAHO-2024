# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 4: IMPORTANCIA POR PERMUTACION
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.inspection import permutation_importance

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

TABLAS.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
REPETICIONES = 20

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

DESCRIPCIONES = {
    "P101": "Tipo de vivienda",
    "P102": "Material de paredes",
    "P103": "Material de pisos",
    "P103A": "Material de techos",
    "P104": "Numero de habitaciones",
    "P104A": "Habitaciones para dormir",
    "P105A": "Tenencia de vivienda",
    "P110": "Procedencia del agua",
    "P111A": "Servicio higienico",
    "P1121": "Alumbrado electrico",
    "P112A": "Tipo de medidor electrico"
}

print("=" * 70)
print("ETAPA 4: PERMUTATION IMPORTANCE")
print("ENAHO 2024")
print("=" * 70)

# 2. CARGAR MODELO Y DATOS

modelo = joblib.load(
    DATOS / "modelo_random_forest.joblib"
)

X_test = pd.read_csv(
    DATOS / "X_test.csv",
    dtype={
        columna: str
        for columna in CATEGORICAS
    }
)

y_test = pd.read_csv(
    DATOS / "y_test.csv"
).iloc[:, 0].astype(int)

print("\nMODELO CARGADO CORRECTAMENTE")
print("Observaciones de prueba:", len(X_test))
print("Variables originales:", X_test.shape[1])
print("Repeticiones por variable:", REPETICIONES)

# 3. VERIFICAR COMPATIBILIDAD

if list(X_test.columns) != list(modelo.feature_names_in_):

    raise ValueError(
        "Las variables no coinciden con el modelo."
    )

if len(X_test) != len(y_test):

    raise ValueError(
        "Las dimensiones de X_test e y_test no coinciden."
    )

# 4. METRICAS UTILIZADAS

metricas = {
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro"
}

print("\nCALCULANDO IMPORTANCIA POR PERMUTACION...")

print("Metrica principal: Balanced Accuracy")
print("Metrica complementaria: F1 Macro")

# 5. EVITAR PARALELISMO ANIDADO

modelo.named_steps[
    "clasificador"
].set_params(n_jobs=1)

# 6. CALCULAR PERMUTATION IMPORTANCE

resultados = permutation_importance(
    estimator=modelo,
    X=X_test,
    y=y_test,
    scoring=metricas,
    n_repeats=REPETICIONES,
    random_state=SEMILLA,
    n_jobs=-1
)

# 7. PROCESAR RESULTADOS

todas_importancias = []
todas_repeticiones = []

for metrica, resultado in resultados.items():

    tabla = pd.DataFrame({

        "Variable": X_test.columns,

        "Descripcion": [
            DESCRIPCIONES.get(v, v)
            for v in X_test.columns
        ],

        "Metrica": metrica,

        "Importancia_media":
            resultado.importances_mean,

        "Desviacion_estandar":
            resultado.importances_std,

        "Importancia_minima":
            resultado.importances.min(axis=1),

        "Importancia_maxima":
            resultado.importances.max(axis=1)

    })

    tabla = tabla.sort_values(
        "Importancia_media",
        ascending=False
    ).reset_index(drop=True)

    tabla.insert(
        0,
        "Ranking",
        np.arange(1, len(tabla) + 1)
    )

    todas_importancias.append(tabla)

    # Guardar resultados individuales

    for i, variable in enumerate(X_test.columns):

        for repeticion, valor in enumerate(
            resultado.importances[i],
            start=1
        ):

            todas_repeticiones.append({
                "Variable": variable,
                "Metrica": metrica,
                "Repeticion": repeticion,
                "Importancia": valor
            })

    print("\n" + "=" * 70)
    print("RESULTADOS:", metrica.upper())
    print("=" * 70)

    print(
        tabla[
            [
                "Ranking",
                "Variable",
                "Importancia_media",
                "Desviacion_estandar"
            ]
        ].round(6).to_string(index=False)
    )

    tabla.to_csv(
        TABLAS / f"pfi_{metrica}.csv",
        index=False,
        encoding="utf-8-sig"
    )

# 8. CONSOLIDAR RESULTADOS

importancias = pd.concat(
    todas_importancias,
    ignore_index=True
)

repeticiones = pd.DataFrame(
    todas_repeticiones
)

importancias.to_csv(
    TABLAS / "permutation_importance.csv",
    index=False,
    encoding="utf-8-sig"
)

repeticiones.to_csv(
    TABLAS / "permutation_repeticiones.csv",
    index=False,
    encoding="utf-8-sig"
)

# 9. IDENTIFICAR VARIABLES PRINCIPALES

principal = importancias.loc[
    importancias["Metrica"]
    == "balanced_accuracy"
]

print("\n" + "=" * 70)
print("CINCO VARIABLES MAS IMPORTANTES")
print("=" * 70)

print(
    principal.head(5)[
        [
            "Variable",
            "Descripcion",
            "Importancia_media",
            "Desviacion_estandar"
        ]
    ].round(6).to_string(index=False)
)

# 10. FINALIZACION

print("\n" + "=" * 70)
print("PERMUTATION IMPORTANCE FINALIZADO")
print("=" * 70)

print("\nARCHIVOS GENERADOS:")

print("- pfi_balanced_accuracy.csv")
print("- pfi_f1_macro.csv")
print("- permutation_importance.csv")
print("- permutation_repeticiones.csv")

print("\nVariables evaluadas:", X_test.shape[1])
print("Repeticiones por variable:", REPETICIONES)

print("\nPROCESO FINALIZADO CORRECTAMENTE")