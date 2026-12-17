# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 5: COMPARACION DE IMPORTANCIAS PFI Y MDI
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from scipy.stats import spearmanr

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

print("=" * 70)
print("ETAPA 5: COMPARACION PFI Y MDI")
print("=" * 70)

# 2. CARGAR MODELO

modelo = joblib.load(
    DATOS / "modelo_random_forest.joblib"
)

preprocesador = modelo.named_steps[
    "preprocesamiento"
]

clasificador = modelo.named_steps[
    "clasificador"
]

variables = list(modelo.feature_names_in_)

# 3. IMPORTANCIA POR IMPUREZA

nombres_transformados = (
    preprocesador.get_feature_names_out()
)

importancias_mdi = (
    clasificador.feature_importances_
)

tabla_transformada = pd.DataFrame({
    "Variable_transformada": nombres_transformados,
    "MDI": importancias_mdi
})

# 4. IDENTIFICAR VARIABLE ORIGINAL

def identificar_variable(nombre):

    nombre = nombre.split("__", 1)[-1]

    if nombre.startswith("missingindicator_"):
        nombre = nombre.replace(
            "missingindicator_", "", 1
        )

    for variable in sorted(
        variables,
        key=len,
        reverse=True
    ):

        if nombre == variable:
            return variable

        if nombre.startswith(variable + "_"):
            return variable

    raise ValueError(
        f"No se pudo identificar: {nombre}"
    )

tabla_transformada["Variable"] = (
    tabla_transformada["Variable_transformada"]
    .apply(identificar_variable)
)

# 5. AGRUPAR IMPORTANCIAS MDI

mdi = (
    tabla_transformada
    .groupby("Variable", as_index=False)["MDI"]
    .sum()
)

mdi = mdi.sort_values(
    "MDI",
    ascending=False
).reset_index(drop=True)

mdi["Ranking_MDI"] = np.arange(
    1, len(mdi) + 1
)

# 6. CARGAR RESULTADOS PFI

pfi = pd.read_csv(
    TABLAS / "pfi_balanced_accuracy.csv",
    encoding="utf-8-sig"
)

pfi = pfi.rename(columns={
    "Ranking": "Ranking_PFI",
    "Importancia_media": "PFI",
    "Desviacion_estandar": "PFI_DE"
})

# 7. COMPARAR AMBOS METODOS

comparacion = pfi[
    [
        "Variable",
        "Descripcion",
        "Ranking_PFI",
        "PFI",
        "PFI_DE"
    ]
].merge(
    mdi,
    on="Variable",
    how="inner",
    validate="one_to_one"
)

assert len(comparacion) == len(variables)

assert np.isclose(
    mdi["MDI"].sum(),
    1.0
)

comparacion["Diferencia_ranking"] = (
    comparacion["Ranking_MDI"]
    - comparacion["Ranking_PFI"]
)

comparacion = comparacion.sort_values(
    "Ranking_PFI"
)

# 8. CORRELACION DE SPEARMAN

rho, p_valor = spearmanr(
    comparacion["Ranking_PFI"],
    comparacion["Ranking_MDI"]
)

# 9. COINCIDENCIA DE VARIABLES PRINCIPALES

top_pfi = set(
    comparacion.nsmallest(
        5, "Ranking_PFI"
    )["Variable"]
)

top_mdi = set(
    comparacion.nsmallest(
        5, "Ranking_MDI"
    )["Variable"]
)

coincidencias = top_pfi.intersection(top_mdi)

# 10. MOSTRAR RESULTADOS

print("\nCOMPARACION DE IMPORTANCIAS")

print(
    comparacion[
        [
            "Variable",
            "Ranking_PFI",
            "PFI",
            "Ranking_MDI",
            "MDI",
            "Diferencia_ranking"
        ]
    ].round(6).to_string(index=False)
)

print("\nCORRELACION ENTRE RANKINGS")
print(f"Spearman: {rho:.4f}")
print(f"Valor p: {p_valor:.4f}")

print("\nCOINCIDENCIA ENTRE LAS CINCO PRINCIPALES")

print(
    "Variables coincidentes:",
    len(coincidencias),
    "de 5"
)

print(
    "Variables:",
    ", ".join(sorted(coincidencias))
)

print(
    "\nSuma de importancias MDI:",
    round(mdi["MDI"].sum(), 6)
)

# 11. GUARDAR RESULTADOS

tabla_transformada.to_csv(
    TABLAS / "mdi_variables_transformadas.csv",
    index=False,
    encoding="utf-8-sig"
)

mdi.to_csv(
    TABLAS / "mdi_variables_originales.csv",
    index=False,
    encoding="utf-8-sig"
)

comparacion.to_csv(
    TABLAS / "comparacion_pfi_mdi.csv",
    index=False,
    encoding="utf-8-sig"
)

resumen = pd.DataFrame({
    "Indicador": [
        "Correlacion de Spearman",
        "Valor p",
        "Coincidencias Top 5",
        "Porcentaje de coincidencia",
        "Variables evaluadas"
    ],
    "Resultado": [
        rho,
        p_valor,
        len(coincidencias),
        len(coincidencias) / 5 * 100,
        len(comparacion)
    ]
})

resumen.to_csv(
    TABLAS / "resumen_comparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("COMPARACION FINALIZADA CORRECTAMENTE")
print("=" * 70)

print("\nARCHIVOS GENERADOS:")
print("- mdi_variables_transformadas.csv")
print("- mdi_variables_originales.csv")
print("- comparacion_pfi_mdi.csv")
print("- resumen_comparacion.csv")