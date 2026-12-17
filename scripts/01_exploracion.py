# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 1: EXPLORACION DE DATOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = PROYECTO / "data/original/Enaho01-2024-100.csv"
TABLAS = PROYECTO / "resultados/tablas"

TABLAS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 1: EXPLORACION DE DATOS ENAHO 2024")
print("=" * 65)

# 2. VERIFICAR ARCHIVO

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No se encontro el archivo: {ARCHIVO}"
    )

# 3. CARGAR DATOS

df = pd.read_csv(
    ARCHIVO,
    encoding="cp1252",
    sep=",",
    dtype="string",
    keep_default_na=False,
    low_memory=False
)

df.columns = df.columns.str.strip().str.upper()

# 4. NORMALIZAR VALORES FALTANTES

for columna in df.columns:
    df[columna] = df[columna].str.strip()

df = df.replace({
    "": pd.NA,
    ".": pd.NA
})

# 5. DIMENSIONES

print("\nDIMENSIONES DE LA BASE")
print("Registros:", len(df))
print("Variables:", len(df.columns))

# 6. VERIFICAR VARIABLES

predictoras = [
    "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A",
    "P110", "P111A", "P1121", "P112A"
]

requeridas = [
    "RESULT", "P1144", "MES", "UBIGEO"
] + predictoras

faltantes = [
    variable for variable in requeridas
    if variable not in df.columns
]

if faltantes:
    raise ValueError(
        f"Variables no encontradas: {faltantes}"
    )

print("\nTodas las variables requeridas estan disponibles.")

# 7. RESULTADO DE ENCUESTA

print("\nRESULTADO DE LA ENCUESTA")

resultado = (
    df["RESULT"]
    .value_counts(dropna=False)
    .sort_index()
)

print(resultado)

# 8. DISTRIBUCION MENSUAL

print("\nDISTRIBUCION POR MES")

mensual = (
    df["MES"]
    .value_counts(dropna=False)
    .sort_index()
)

print(mensual)

# 9. ENTREVISTAS COMPLETAS

completas = df.loc[df["RESULT"] == "1"].copy()

print("\nENTREVISTAS COMPLETAS:", len(completas))

# 10. VARIABLE OBJETIVO

validas = completas.loc[
    completas["P1144"].isin(["0", "1"])
].copy()

distribucion = (
    validas["P1144"]
    .value_counts()
    .reindex(["0", "1"], fill_value=0)
)

objetivo = pd.DataFrame({
    "Codigo": ["0", "1"],
    "Categoria": [
        "Sin Internet",
        "Con Internet"
    ],
    "Frecuencia": distribucion.values
})

objetivo["Porcentaje"] = (
    objetivo["Frecuencia"]
    / len(validas) * 100
)

print("\nDISTRIBUCION DEL OBJETIVO")
print(objetivo.to_string(index=False))

# 11. VALORES FALTANTES

auditoria = pd.DataFrame({
    "Variable": predictoras,
    "Faltantes": validas[predictoras].isna().sum().values,
    "Porcentaje": validas[predictoras].isna().mean().values * 100
})

auditoria = auditoria.sort_values(
    "Porcentaje",
    ascending=False
)

print("\nVALORES FALTANTES")
print(auditoria.to_string(index=False))

# 12. GUARDAR RESULTADOS

objetivo.to_csv(
    TABLAS / "distribucion_objetivo.csv",
    index=False,
    encoding="utf-8-sig"
)

auditoria.to_csv(
    TABLAS / "auditoria_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

resumen = pd.DataFrame({
    "Indicador": [
        "Registros originales",
        "Variables originales",
        "Entrevistas completas",
        "Registros validos",
        "Variables predictoras"
    ],
    "Resultado": [
        len(df),
        len(df.columns),
        len(completas),
        len(validas),
        len(predictoras)
    ]
})

resumen.to_csv(
    TABLAS / "resumen_exploracion.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("EXPLORACION FINALIZADA CORRECTAMENTE")
print("=" * 65)