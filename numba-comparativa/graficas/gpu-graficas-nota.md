# Nota — gráficas de la fase GPU (benchmarks v2)

Campaña 2026-11-29 20:03–20:14 CST, 46/46 JSONs, 7 reps, semilla 12345,
mediana primaria, IC 95% por bootstrap (10 000 remuestreos, según `meta`
de `analisis_gpu.json`). Fuente: `resultados/gpu/analisis_gpu.json` y
`resultados/gpu/resumen_gpu.md`. Estilo: mismo que las gráficas v2
(`generar_graficas_v2.py`: matplotlib Agg, dpi 150).

## Qué muestra cada gráfica

De Neon (`generar_graficas_gpu.py`, 2026-11-29 20:21):

- `gpu-speedup-compute.png` — Speedup GPU vs CPU-A (MKL) en cómputo puro,
  FP32, Magi, por carga y framework, con IC 95%. matmul ~10.6x, solve
  ~10.8x, eigh ~6.6x, svd ~2.7x.
- `gpu-speedup-e2e.png` — Lo mismo en extremo a extremo (con
  transferencias): matmul 6.4x, solve 8.8x, eigh 6.4x, svd 2.7x.
  JAX pierde más por sus transferencias.
- `gpu-e2e-vs-compute.png` — Costo de transferencia: E2E / cómputo puro
  por carga y framework. matmul FP32 es donde más pesa (hasta 2.03x
  en JAX).
- `gpu-envoltorios.png` — Cómputo puro relativo a C++ (= 1): C++ ≈ CuPy
  en matmul, JAX ~10% más lento; empate triple en eigh y svd.
- `gpu-fp64-vs-fp32.png` — Cuánto más lenta es FP64 que FP32 en cómputo
  puro: matmul FP64 ~22.6x más lento que FP32 en GPU (Pascal 1/32),
  ~2x en CPU; solve FP64 ~10x en GPU.
- `gpu-transferencias.png` — Desglose E2E apilado (H2D + cómputo + D2H)
  en ms, FP32, Magi. Se ve el D2H de JAX en matmul (73.97 ms).

De Carbon (`generar_graficas_gpu_carbon.py`, 2026-11-29 20:24):

- `gpu-ranking-fp32.png` — Ranking por carga en Magi FP32 en tiempos
  absolutos (ms, escala log): cómputo puro vs extremo a extremo, por
  framework (C++, CuPy, JAX, CPU-A MKL, CPU-B OpenBLAS). Es la única
  gráfica de tiempos absolutos de la serie; las demás son speedups.
- `gpu-comparacion-bloqueada.png` — La comparación GTX 1070 vs RTX 3050
  como BLOQUEADA: VRAM de HAL fallada (14,784 errores / 0.25 GiB y
  54,553 / 1.0 GiB en round-trip H2D→D2H; Magi 0 errores; conteos de la re-verificación post-campaña — el hallazgo original del plan fue 14,632 / 51,140 y coinciden los índices (9393, 9457)). No contiene
  ningún número GPU de HAL: no hay duelo entre GPUs hasta
  diagnosticar/reparar la VRAM. HAL aporta solo su pata CPU (válida).
- `gpu-cpu-mkl-vs-openblas.png` — Pata CPU FP32: speedup de OpenBLAS vs
  MKL por carga y máquina, con IC 95%. MKL gana en solve (0.87x),
  eigh (0.73x Magi / 0.70x HAL) y svd (0.73x Magi / 0.43x HAL);
  en matmul empatan (1.00x Magi / 0.93x HAL).

Tabla completa con medianas y speedups: `tabla_resultados_gpu.md`
(Neon). Datos crudos: `resultados/gpu/campaign/` (46 JSONs).

## Advertencias que llevan las gráficas

- SVD: C++ usa `gesvd` y JAX/CuPy `gesdd` (algoritmo distinto); el
  contraste válido es JAX vs CuPy. Además el D2H de C++ en SVD solo
  copia los valores singulares S (8 KB, 0.02 ms), mientras JAX/CuPy
  copian U+S+Vt (~40 MB): el % de transferencia de SVD no es
  comparable entre frameworks.
- JAX mide `t_compute` por reloj de pared con `block_until_ready` y CuPy/C++ usan eventos CUDA: la asimetría existe, pero NO explica el ~10% de JAX en matmul. El residuo por repetición `e2e - (h2d+compute+d2h)` en CuPy tiene mediana 0.015–0.045 ms, mientras el gap JAX–CuPy en cómputo es 9.53 ms (~200x mayor); con el mismo método, en matmul FP64 el gap es solo ~1% y en eigh/svd ~0.2%. El 10% es diferencia real de rendimiento (kernel SGEMM de XLA frente a cuBLAS en Pascal FP32), no un artefacto de medición. El e2e (reloj de pared en los tres) sí es homogéneo.
- El D2H de JAX NO incluye sincronización: `block_until_ready()` ya sincroniza dentro de `t_compute` y `t_d2h` es el `np.asarray` posterior, una copia limpia. El D2H lento de JAX es real: 73.97 ms para 144 MB ~ 1.9 GB/s en matmul FP32, frente a CuPy 21.76 ms ~ 6.6 GB/s y C++ 27.67 ms ~ 5.2 GB/s.
- Referencia CPU-A de SVD en Magi bimodal: reps 1–3 ~2430 ms, reps
  4–7 ~2790–2940 ms (IQR 426 ms); por eso el IC del speedup de SVD
  es ancho ([2.35, 2.78]). HAL no muestra ese salto.
- FP64 solo se corrió en matmul y solve; la inversión en FP64 no está
  medida en eigh ni svd. En eigh/svd FP64 solo hay CPU-A (sin CPU-B).

## Veredicto breve de la metodología (Carbon, revisión 2026-11-29)

**Apta con observaciones.** Lo verificado contra los 46 JSONs: 7 reps y
semilla 12345 en los 46; governor `performance` en los 46; TF32 off en
los 18 GPU; 2 warmups fuera del reloj; checksums 0 fallos en 46
(error relativo máx. 3.14e-07); GPU de Magi máx. 61 °C (pre/post por
carga, sin throttling aparente); e2e = h2d + cómputo + d2h en todos
los registros (sumas verificadas). Observaciones: (1) la definición
de `t_compute` no es idéntica entre frameworks (JAX pared+sync vs eventos CUDA en CuPy/C++), pero NO explica el ~10% de JAX en matmul (residuo mediano 0.015–0.045 ms frente a un gap de 9.53 ms; en FP64 el gap es ~1% y en eigh/svd ~0.2%): el 10% es diferencia real de rendimiento, no artefacto; el ranking e2e no se ve afectado; (2) el D2H de SVD
de C++ no es comparable (solo S); (3) la referencia MKL de SVD en
Magi es bimodal y ensancha su IC; (4) CORREGIDO 2026-11-29 (revisión Hydrogen): no existe discrepancia de bootstrap — Carbon leyó un borrador. El `resumen_gpu.md` publicado y `meta` de `analisis_gpu.json` dicen ambos 10 000 remuestreos (`nboot: 10000`); no se cambia ningún archivo por este punto; (5) telemetría térmica solo pre/post en
GPU y nula en CPU (HAL sin dato térmico); (6) un solo tamaño por
carga: los resultados son específicos de ese tamaño, sin curva de
escalado. Ninguna observación invalida las conclusiones principales
(FP32 GPU gana, FP64 invierte, transferencias mandan en matmul,
comparación entre GPUs bloqueada).
