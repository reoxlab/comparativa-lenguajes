# Tiempo de compilación de Cython (HAL)

Medición del tiempo de compilación estática de los módulos Cython de la serie comparativa de lenguajes, en HAL (única máquina de la campaña; nunca mezclar arquitecturas). Fecha: 2026-11-29.

## Método

Comando exacto de la campaña (`run_campaign.sh` y `run_campaign_nbody.sh`):

- Bratu: `env CC=gcc CFLAGS="-O3 -march=native" /home/rixuko/.conda/envs/intel-python/bin/python setup_cython.py build_ext --inplace`
- N-cuerpos: `env CC=gcc CFLAGS="-O3 -march=native" /home/rixuko/.conda/envs/intel-python/bin/python setup_nbody.py build_ext --inplace`

Compilación limpia desde cero en cada repetición: se borran el C generado (`bratu_cy.c` / `nbody_cy.c`), el `.so` y el directorio `build/` antes de construir. Se mide el proceso completo (traducción Cython `.pyx` → `.c` + compilación gcc `-O3` + enlazado). Tres repeticiones por módulo; la mediana es el valor central.

## Resultados (HAL, i5-11260H)

| Módulo | rep1 | rep2 | rep3 | Mediana |
| --- | --- | --- | --- | --- |
| Bratu (`bratu_cy`, 104 líneas, C generado 1.26 MB) | 4.61 s | 4.61 s | 4.61 s | **4.61 s** |
| N-cuerpos (`nbody_cy`, 110 líneas, C generado 1.26 MB) | 4.59 s | 4.59 s | 4.60 s | **4.59 s** |

## Toolchain

Cython 3.3.2 (conda-forge), Python 3.11.11 (Intel), NumPy 2.3.2, setuptools 73.0.1, gcc 15.2.0, entorno conda `intel-python`, HAL i5-11260H @ 2.60 GHz.

## Lectura

La compilación estática completa toma ~4.6 s por módulo y se paga una sola vez, antes de ejecutar; a diferencia de Numba, no hay pausas de compilación durante la ejecución. Verificación posterior: los `.so` reconstruidos se importan sin error (`import bratu_cy, nbody_cy` OK).
