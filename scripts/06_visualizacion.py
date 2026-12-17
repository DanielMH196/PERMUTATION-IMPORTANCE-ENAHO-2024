# ============================================================
# PROYECTO: PERMUTATION IMPORTANCE - ENAHO 2024
# ETAPA 6: VISUALIZACION DE RESULTADOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

TABLAS = PROYECTO / "resultados/tablas"
GRAFICOS = PROYECTO / "resultados/graficos"

GRAFICOS.mkdir(parents=True, exist_ok=True)

AZUL = "#2563EB"
VERDE = "#059669"
ROJO = "#DC2626"
GRIS = "#64748B"
OSCURO = "#1E293B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

print("=" * 65)
print("ETAPA 6: VISUALIZACION DE RESULTADOS")
print("=" * 65)


def guardar(fig, nombre):

    fig.tight_layout()

    fig.savefig(
        GRAFICOS / nombre,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Grafico generado:", nombre)


# 2. DISTRIBUCION DE LA VARIABLE OBJETIVO

objetivo = pd.read_csv(
    TABLAS / "distribucion_objetivo.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))

barras = ax.bar(
    objetivo["Categoria"],
    objetivo["Frecuencia"],
    color=[ROJO, AZUL],
    width=0.5
)

for barra, frecuencia, porcentaje in zip(
    barras,
    objetivo["Frecuencia"],
    objetivo["Porcentaje"]
):

    ax.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height() + 100,
        f"{frecuencia:,}\n({porcentaje:.2f}%)",
        ha="center",
        fontweight="bold"
    )

ax.set_title(
    "Distribución del acceso a Internet"
)

ax.set_ylabel("Número de hogares")
ax.set_ylim(0, 6800)
ax.grid(axis="y", alpha=0.2)

guardar(fig, "01_distribucion_objetivo.png")


# 3. EVALUACION DEL MODELO

metricas = pd.read_csv(
    TABLAS / "evaluacion_modelos.csv"
)

columnas = [
    "Accuracy",
    "Balanced_Accuracy",
    "F1_macro",
    "ROC_AUC"
]

etiquetas = [
    "Accuracy",
    "Balanced\nAccuracy",
    "F1 macro",
    "ROC-AUC"
]

x = np.arange(len(columnas))
ancho = 0.35

fig, ax = plt.subplots(figsize=(10, 5.5))

b1 = ax.bar(
    x - ancho / 2,
    metricas.iloc[0][columnas].astype(float),
    ancho,
    label="Modelo de referencia",
    color=GRIS
)

b2 = ax.bar(
    x + ancho / 2,
    metricas.iloc[1][columnas].astype(float),
    ancho,
    label="Random Forest",
    color=AZUL
)

ax.bar_label(b1, fmt="%.3f", padding=3)
ax.bar_label(b2, fmt="%.3f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(etiquetas)

ax.set_ylim(0, 1.15)
ax.set_ylabel("Puntuación")

ax.set_title(
    "Evaluación del rendimiento predictivo"
)

ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.2)

guardar(fig, "02_evaluacion_modelos.png")


# 4. MATRIZ DE CONFUSION

matriz = pd.read_csv(
    TABLAS / "matriz_confusion.csv",
    index_col=0
).to_numpy()

fig, ax = plt.subplots(figsize=(7, 6))

imagen = ax.imshow(
    matriz,
    cmap="Blues"
)

for i in range(2):

    for j in range(2):

        ax.text(
            j,
            i,
            str(matriz[i, j]),
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color=(
                "white"
                if matriz[i, j] > matriz.max() / 2
                else OSCURO
            )
        )

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels([
    "Sin Internet",
    "Con Internet"
])

ax.set_yticklabels([
    "Sin Internet",
    "Con Internet"
])

ax.set_xlabel("Clase predicha")
ax.set_ylabel("Clase real")

ax.set_title(
    "Matriz de confusión: Random Forest"
)

fig.colorbar(imagen, ax=ax)

guardar(fig, "03_matriz_confusion.png")


# 5. PERMUTATION IMPORTANCE PRINCIPAL

pfi = pd.read_csv(
    TABLAS / "pfi_balanced_accuracy.csv"
)

orden = pfi.sort_values(
    "Importancia_media"
)

colores = [
    AZUL if valor >= 0 else ROJO
    for valor in orden["Importancia_media"]
]

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    orden["Descripcion"],
    orden["Importancia_media"] * 100,
    xerr=orden["Desviacion_estandar"] * 100,
    color=colores,
    capsize=4,
    alpha=0.9
)

ax.axvline(0, color=OSCURO, linewidth=1)

ax.set_title(
    "Permutation Importance: Balanced Accuracy",
    fontweight="bold"
)

ax.set_xlabel(
    "Disminución media del rendimiento (puntos porcentuales)"
)

ax.grid(axis="x", alpha=0.2)

guardar(fig, "04_permutation_importance.png")


# 6. PERMUTATION IMPORTANCE CON F1 MACRO

f1 = pd.read_csv(
    TABLAS / "pfi_f1_macro.csv"
).sort_values("Importancia_media")

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    f1["Descripcion"],
    f1["Importancia_media"] * 100,
    xerr=f1["Desviacion_estandar"] * 100,
    color=[
        VERDE if valor >= 0 else ROJO
        for valor in f1["Importancia_media"]
    ],
    capsize=4
)

ax.axvline(0, color=OSCURO, linewidth=1)

ax.set_title(
    "Permutation Importance: F1 macro",
    fontweight="bold"
)

ax.set_xlabel(
    "Disminución media de F1 macro (puntos porcentuales)"
)

ax.grid(axis="x", alpha=0.2)

guardar(fig, "05_permutation_f1_macro.png")


# 7. DISTRIBUCION DE LAS 20 PERMUTACIONES

repeticiones = pd.read_csv(
    TABLAS / "permutation_repeticiones.csv"
)

repeticiones = repeticiones.loc[
    repeticiones["Metrica"]
    == "balanced_accuracy"
]

variables = pfi["Variable"].tolist()[::-1]

datos = [
    repeticiones.loc[
        repeticiones["Variable"] == variable,
        "Importancia"
    ].to_numpy() * 100
    for variable in variables
]

fig, ax = plt.subplots(figsize=(10, 7))

ax.boxplot(
    datos,
    orientation="horizontal",
    tick_labels=variables,
    patch_artist=True,
    showmeans=True,
    boxprops={
        "facecolor": "#BFDBFE",
        "edgecolor": AZUL
    },
    medianprops={
        "color": OSCURO,
        "linewidth": 1.8
    }
)

ax.axvline(
    0,
    color=ROJO,
    linestyle="--"
)

ax.set_title(
    "Variabilidad de las 20 permutaciones"
)

ax.set_xlabel(
    "Disminución de Balanced Accuracy (puntos porcentuales)"
)

ax.grid(axis="x", alpha=0.2)

guardar(fig, "06_variabilidad_permutaciones.png")


# 8. COMPARACION DE RANKINGS PFI Y MDI

comparacion = pd.read_csv(
    TABLAS / "comparacion_pfi_mdi.csv"
)

fig, ax = plt.subplots(figsize=(9, 7))

for _, fila in comparacion.iterrows():

    ax.plot(
        [0, 1],
        [
            fila["Ranking_PFI"],
            fila["Ranking_MDI"]
        ],
        marker="o",
        linewidth=1.8,
        color=(
            AZUL
            if fila["Ranking_PFI"] <= 5
            else GRIS
        ),
        alpha=0.8
    )

    ax.text(
        -0.04,
        fila["Ranking_PFI"],
        fila["Variable"],
        ha="right",
        va="center"
    )

    ax.text(
        1.04,
        fila["Ranking_MDI"],
        fila["Variable"],
        ha="left",
        va="center"
    )

ax.set_xlim(-0.3, 1.3)
ax.set_ylim(11.7, 0.3)

ax.set_xticks([0, 1])
ax.set_xticklabels(["PFI", "MDI"])

ax.set_yticks(range(1, 12))
ax.set_ylabel("Posición en el ranking")

ax.set_title(
    "Comparación de rankings: PFI frente a MDI",
    fontweight="bold"
)

ax.grid(axis="y", alpha=0.2)

guardar(fig, "07_comparacion_rankings.png")


# 9. EFECTO DE PERMUTAR LA VARIABLE PRINCIPAL

evaluacion = pd.read_csv(
    TABLAS / "evaluacion_modelos.csv"
)

rendimiento_original = evaluacion.loc[
    evaluacion["Modelo"] == "Random Forest",
    "Balanced_Accuracy"
].iloc[0]

principal = pfi.iloc[0]

rendimiento_permutado = (
    rendimiento_original
    - principal["Importancia_media"]
)

fig, ax = plt.subplots(figsize=(8, 5.5))

barras = ax.bar(
    [
        "Datos originales",
        f"Permutando {principal['Variable']}"
    ],
    [
        rendimiento_original * 100,
        rendimiento_permutado * 100
    ],
    color=[AZUL, ROJO],
    width=0.5
)

ax.bar_label(
    barras,
    fmt="%.2f%%",
    padding=5,
    fontweight="bold"
)

ax.set_ylim(0, 80)

ax.set_ylabel("Balanced Accuracy (%)")

ax.set_title(
    "Efecto de permutar la variable más importante"
)

ax.text(
    0.5,
    73,
    f"Disminución: {principal['Importancia_media'] * 100:.2f} puntos porcentuales",
    ha="center",
    fontweight="bold",
    color=ROJO
)

ax.grid(axis="y", alpha=0.2)

guardar(fig, "08_efecto_permutacion.png")


# 10. FINALIZACION

print("\n" + "=" * 65)
print("VISUALIZACION FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("\nTotal de graficos generados: 8")
print("Resolucion: 300 DPI")
print("Carpeta:", GRAFICOS)