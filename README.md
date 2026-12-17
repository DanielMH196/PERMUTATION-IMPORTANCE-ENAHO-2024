# Permutation Importance aplicado a ENAHO 2024

## 1. Información académica

| Información | Detalle |
|---|---|
| Autor | Cliver Daniel Mamani Huatta |
| Código | 231211 |
| Universidad | Universidad Nacional del Altiplano de Puno |
| Escuela Profesional | Ingeniería Estadística e Informática |
| Asignatura | Ciencia de Datos I |
| Docente | Torres Cruz Fred |
| Tema | Permutation Importance |

## 2. Descripción del proyecto

Aplicación del método Permutation Feature Importance (PFI)
para identificar las variables predictoras más relevantes
del acceso a Internet en los hogares, utilizando microdatos
de la Encuesta Nacional de Hogares (ENAHO 2024).

El estudio utiliza Random Forest como modelo predictivo y
compara la importancia por permutación con la importancia
por disminución de impureza (MDI).

## 3. Objetivo

Evaluar la importancia de las características de la vivienda
y del hogar mediante la disminución del rendimiento predictivo
de Random Forest al permutar individualmente las variables.

## 4. Fuente de datos

- Institución: Instituto Nacional de Estadística e Informática.
- Encuesta: ENAHO 2024.
- Módulo: 100 - Características de la vivienda y del hogar.
- Periodo analizado: abril, mayo y junio de 2024.
- Registros originales: 11 120.
- Variables originales: 331.
- Entrevistas completas analizadas: 6 243.
- Variable objetivo: P1144 (acceso a Internet).
- Variables predictoras: 11.

Portal de microdatos del INEI:

https://proyectos.inei.gob.pe/microdatos/

## 5. Variables predictoras

| Código | Descripción | Tipo |
|---|---|---|
| P101 | Tipo de vivienda | Categórica |
| P102 | Material de paredes | Categórica |
| P103 | Material de pisos | Categórica |
| P103A | Material de techos | Categórica |
| P104 | Número de habitaciones | Numérica |
| P104A | Habitaciones para dormir | Numérica |
| P105A | Tenencia de vivienda | Categórica |
| P110 | Procedencia del agua | Categórica |
| P111A | Servicio higiénico | Categórica |
| P1121 | Alumbrado eléctrico | Categórica |
| P112A | Tipo de medidor eléctrico | Categórica |

## 6. Metodología

- Selección de entrevistas completas.
- Tratamiento de valores faltantes y no aplicables.
- División estratificada: 80% entrenamiento y 20% prueba.
- Entrenamiento: 4994 observaciones.
- Prueba: 1249 observaciones.
- Codificación One-Hot de variables categóricas.
- Imputación numérica mediante la mediana del entrenamiento.
- Random Forest con 200 árboles.
- Ponderación de clases mediante balanced_subsample.
- Semilla aleatoria: 42.
- Permutation Importance con 20 repeticiones por variable.
- Métricas: Balanced Accuracy y F1 macro.
- Comparación con MDI y correlación de Spearman.

El preprocesamiento se integra en un Pipeline para evitar
ajustarlo con los datos de prueba y permitir la permutación
de las 11 variables originales.

## 7. Fundamento de Permutation Importance

La importancia por permutación mide la disminución del
rendimiento de un modelo cuando se desordenan aleatoriamente
los valores de una variable predictora.

I_j = S_original - promedio(S_permutado)

Una importancia positiva elevada indica mayor dependencia
predictiva del modelo respecto a la variable evaluada.

Las importancias negativas indican que, en promedio,
el rendimiento aumentó después de realizar la permutación.

## 8. Resultados de evaluación

| Métrica | Referencia | Random Forest |
|---|---:|---:|
| Accuracy | 0.9087 | 0.8135 |
| Balanced Accuracy | 0.5000 | 0.6527 |
| Recall sin Internet | 0.0000 | 0.4561 |
| F1 macro | 0.4761 | 0.6004 |
| ROC-AUC | 0.5000 | 0.7535 |
| Average Precision | 0.0913 | 0.2491 |

![Evaluación de modelos](resultados/graficos/02_evaluacion_modelos.png)

## 9. Resultados de Permutation Importance

Métrica principal: Balanced Accuracy.

| Ranking | Variable | Importancia media |
|---:|---|---:|
| 1 | Material de pisos | 0.044418 |
| 2 | Habitaciones para dormir | 0.043583 |
| 3 | Número de habitaciones | 0.027984 |
| 4 | Tenencia de vivienda | 0.020206 |
| 5 | Material de paredes | 0.015776 |

![Permutation Importance](resultados/graficos/04_permutation_importance.png)

El material de pisos obtuvo la mayor importancia media.
Su permutación redujo la Balanced Accuracy en aproximadamente
4.44 puntos porcentuales.

Las habitaciones destinadas a dormir presentaron una
importancia similar, con una reducción de 4.36 puntos
porcentuales.

Las barras de error representan la desviación estándar de
las 20 permutaciones y no intervalos de confianza.

![Efecto de la permutación](resultados/graficos/08_efecto_permutacion.png)

## 10. Comparación entre PFI y MDI

- Correlación de Spearman: 0.5000.
- Valor p exploratorio: 0.1173.
- Coincidencia entre las cinco principales variables: 80%.

Los métodos presentan una concordancia moderada en sus
rankings, aunque la correlación no es estadísticamente
significativa al nivel del 5%.

![Comparación de rankings](resultados/graficos/07_comparacion_rankings.png)

## 11. Estructura del repositorio

    PERMUTATION-IMPORTANCE-ENAHO-2024/
    |
    |-- data/
    |   |-- original/
    |   |-- procesada/
    |
    |-- scripts/
    |   |-- 01_exploracion.py
    |   |-- 02_preparacion.py
    |   |-- 03_entrenamiento.py
    |   |-- 04_permutation_importance.py
    |   |-- 05_comparacion.py
    |   |-- 06_visualizacion.py
    |
    |-- resultados/
    |   |-- graficos/
    |   |-- tablas/
    |
    |-- docs/
    |-- .gitignore
    |-- requirements.txt
    |-- README.md

## 12. Instrucciones de reproducción

### Clonar el repositorio

```powershell
git clone https://github.com/DanielMH196/PERMUTATION-IMPORTANCE-ENAHO-2024.git
cd PERMUTATION-IMPORTANCE-ENAHO-2024
```

### Crear el entorno virtual

Se utilizó Python 3.13.

```powershell
py -3.13 -m venv .venv
```

### Instalar dependencias

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Obtener los datos

Descargar los microdatos correspondientes a ENAHO 2024
desde el portal oficial del INEI.

Seleccionar el módulo 100 y el periodo correspondiente
a abril, mayo y junio de 2024.

Colocar el archivo CSV en la siguiente ruta:

    data/original/Enaho01-2024-100.csv

La base utilizada contiene 11 120 registros y 331 variables.
Estas dimensiones permiten verificar que se está utilizando
el mismo archivo de entrada.

Los microdatos y archivos procesados no se redistribuyen
en este repositorio. Deben obtenerse de la fuente oficial.

### Ejecutar el análisis

```powershell
.\.venv\Scripts\python.exe scripts/01_exploracion.py
.\.venv\Scripts\python.exe scripts/02_preparacion.py
.\.venv\Scripts\python.exe scripts/03_entrenamiento.py
.\.venv\Scripts\python.exe scripts/04_permutation_importance.py
.\.venv\Scripts\python.exe scripts/05_comparacion.py
.\.venv\Scripts\python.exe scripts/06_visualizacion.py
```

Los scripts deben ejecutarse en el orden indicado.

Los resultados se almacenan automáticamente en:

- resultados/tablas/
- resultados/graficos/

## 13. Limitaciones

- El análisis corresponde al segundo trimestre de 2024.
- Existe desbalance entre las clases de la variable objetivo.
- Las proporciones analizadas no son estimaciones nacionales
  ponderadas por el diseño muestral.
- Permutation Importance depende del modelo, los datos
  de evaluación y la métrica seleccionada.
- Las variables correlacionadas pueden compartir o reducir
  su importancia individual.
- La permutación puede generar combinaciones de características
  poco realistas.
- La importancia predictiva no implica causalidad.

## 14. Conclusiones

Random Forest obtuvo una Balanced Accuracy de 65.27%,
superando el 50% del modelo de referencia.

Permutation Importance permitió identificar el material
de pisos, las habitaciones destinadas a dormir y el número
de habitaciones como las variables con mayor importancia
media según Balanced Accuracy.

La comparación con MDI permitió identificar coincidencias
y diferencias entre ambos métodos de importancia.

Los resultados evidencian la utilidad de Permutation Importance
como herramienta de interpretación global de modelos predictivos.

## 15. Referencias

- Instituto Nacional de Estadística e Informática. ENAHO 2024.
- Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32.
- Scikit-learn. Permutation Feature Importance.
  https://scikit-learn.org/stable/modules/permutation_importance.html

