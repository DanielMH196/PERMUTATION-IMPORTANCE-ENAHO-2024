# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 2: LIMPIEZA Y PREPARACION DE DATOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = PROYECTO / "data/original/Enaho01-2024-100.csv"
SALIDA = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)
TABLAS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 2: PREPARACION DE DATOS")
print("=" * 65)

# 2. CARGAR BASE ORIGINAL

df = pd.read_csv(
    ARCHIVO,
    encoding="cp1252",
    sep=",",
    dtype="string",
    keep_default_na=False,
    low_memory=False
)

df.columns = df.columns.str.strip().str.upper()

for columna in df.columns:
    df[columna] = df[columna].str.strip()

df = df.replace({
    "": pd.NA,
    ".": pd.NA
})

print("\nRegistros originales:", len(df))

# 3. SELECCIONAR ENTREVISTAS COMPLETAS

df = df.loc[
    (df["RESULT"] == "1") &
    (df["P1144"].isin(["0", "1"]))
].copy()

df = df.reset_index(drop=True)

print("Registros validos:", len(df))

# 4. DEFINIR VARIABLES PREDICTORAS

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

PREDICTORAS = NUMERICAS + CATEGORICAS

X = df[PREDICTORAS].copy()

y = df["P1144"].astype(int)

y.name = "acceso_internet"

# 5. TRATAR VALORES NO APLICABLES

X["P112A"] = X["P112A"].astype("string")

no_aplica = (
    X["P1121"].eq("0") &
    X["P112A"].isna()
).fillna(False)

X.loc[no_aplica, "P112A"] = "NO_APLICA"

print("\nP112A no aplicables:", no_aplica.sum())

# 6. PREPARAR VARIABLES NUMERICAS

for columna in NUMERICAS:

    X[columna] = pd.to_numeric(
        X[columna],
        errors="coerce"
    ).astype(float)

# 7. PREPARAR VARIABLES CATEGORICAS

for columna in CATEGORICAS:

    X[columna] = (
        X[columna]
        .astype("string")
        .fillna("SIN_DATO")
        .astype(object)
    )

# 8. CREAR BASE ANALITICA

base = X.copy()

base["acceso_internet"] = y

base.to_csv(
    SALIDA / "enaho2024_limpia.csv",
    index=False,
    encoding="utf-8-sig"
)

# 9. DIVISION ESTRATIFICADA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. GUARDAR PARTICIONES

X_train.to_csv(
    SALIDA / "X_train.csv",
    index=False
)

X_test.to_csv(
    SALIDA / "X_test.csv",
    index=False
)

y_train.to_csv(
    SALIDA / "y_train.csv",
    index=False
)

y_test.to_csv(
    SALIDA / "y_test.csv",
    index=False
)

# 11. DOCUMENTAR VARIABLES

variables = pd.DataFrame({
    "Variable": PREDICTORAS,
    "Tipo": [
        "Numerica" if v in NUMERICAS
        else "Categorica"
        for v in PREDICTORAS
    ]
})

variables.to_csv(
    TABLAS / "variables_predictoras.csv",
    index=False,
    encoding="utf-8-sig"
)

# 12. RESUMEN DE PREPARACION

resumen = pd.DataFrame({
    "Indicador": [
        "Registros validos",
        "Entrenamiento",
        "Prueba",
        "Variables predictoras",
        "Variables numericas",
        "Variables categoricas",
        "P112A no aplicables",
        "Semilla aleatoria"
    ],
    "Resultado": [
        len(X),
        len(X_train),
        len(X_test),
        len(PREDICTORAS),
        len(NUMERICAS),
        len(CATEGORICAS),
        int(no_aplica.sum()),
        42
    ]
})

resumen.to_csv(
    TABLAS / "resumen_preparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDISTRIBUCION DEL OBJETIVO")
print(y.value_counts().sort_index())

print("\nDIVISION DE DATOS")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

print("\nVARIABLES PREDICTORAS")
print(variables.to_string(index=False))

print("\n" + "=" * 65)
print("PREPARACION FINALIZADA CORRECTAMENTE")
print("=" * 65)