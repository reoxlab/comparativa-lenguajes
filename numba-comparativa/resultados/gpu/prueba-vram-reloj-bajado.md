# Prueba de VRAM con reloj de memoria bajado — HAL (RTX 3050 Laptop, 4 GB)

Fecha: 2026-11-29 ~20:41–20:45 CST. Orden de Francisco; garantía Dell ya expirada (no se revisó).

## Método

Réplica en C++ CUDA puro de la prueba de la campaña GPU v2 (arange `int64`,
round-trip H2D→D2H, verificación en host; conteo de elementos distintos).
Fuente y binario en HAL: `/home/rixuko/vram-test/vram_roundtrip.cu` y
`vram_roundtrip` (compilado con nvcc 12.9, `-ccbin gcc-14 -arch=sm_86`).
GPU en reposo, escritorio con 3 monitores activo.

Nota sobre los números base: la campaña contó 14,632 errores en 0.25 GiB y
51,140 en 1.0 GiB con la prueba CuPy/JAX (métrica distinta); su confirmación
en C++ puro dio 5,945 y 5,962 errores en 256 MiB. Esta réplica C++ da 5,999
en 256 MiB: mismo orden, mismas direcciones (primer fallo en el índice 9457,
esperado 9457, leído 360777262321, igual que en la campaña).

## Resultados

| Reloj de memoria | 256 MiB | 1.0 GiB |
| --- | --- | --- |
| Stock, 6001 MHz | 5,999 errores | 26,080 errores |
| Bajado, 5501 MHz | 4,940 errores (2ª corrida: 5,011) | 20,106 errores |

El bloqueo se pidió a 5001 MHz y el driver lo dejó en 5501 MHz (paso mínimo
que acepta). Un segundo intento a 4001 MHz también quedó en 5501 MHz: el
driver no permite bloquear la memoria por debajo de 5501 MHz en esta GPU,
así que no se pudo probar un reloj más bajo por `nvidia-smi`.

## Veredicto

**Celdas muertas/débiles, no solo VRAM marginal.** Bajar el reloj 500 MHz
recorta los errores ~20 %, pero las mismas direcciones deterministas siguen
fallando (9457, 11473, 13393, 15473, 33521, 35537, 37457, 39521, 39537…)
y quedan miles de errores en ambos tamaños.

**No vale la pena dejar el reloj bajado permanente.** Es un paliativo que
cuesta ~8 % de ancho de banda de memoria, no elimina el fallo y no devuelve
la confianza para entrenamientos ni benchmarks: la GPU sigue sin ser fiable
para cómputo sin verificación por checksum. Uso recomendado: solo pantalla
(lo que ya hace con los 3 monitores).

Relojes restaurados a stock (6001 MHz) al terminar cada prueba; verificación
final con `nvidia-smi` correcta.
