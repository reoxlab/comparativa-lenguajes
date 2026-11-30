# Diagnóstico de la VRAM de HAL — RTX 3050 Laptop 4 GB

Fecha: 2026-11-29 ~20:39–21:00 CST. Diagnóstico, sin reparación: no se flasheó
BIOS/firmware, no se instalaron drivers, no se tocó voltaje. El único cambio
de relojes fue temporal y reversible (ver §4), restaurado y verificado.

Método: round-trip CuPy `int64` H2D→D2H con verificación en host (patrón
`arange`, más ceros, unos, aleatorio, alternantes y walking-bits), env conda
`jax-gpu` (CuPy 14.2.0). Script:
`resultados/gpu/vram-diag/vram_diag.py` (copia junto a esta nota).
Datos brutos por corrida (índices, valores esperados/leídos) en HAL:
`/home/rixuko/gpu-benchmarks/resultados/gpu/vram-diag/` (`.npz` + JSON por fase).
Resumen de la campaña y plan: `resumen_gpu.md`, `04-benchmarks-gpu-plan.md`.

## 1. Estado del hardware y del driver

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, sm_86, 16 SM), 4,096 MiB
  GDDR6, bus 128 bits, PCIe Gen4 x8, VBIOS 94.07.3B.80.51, UUID
  GPU-26889065-91f9-44da-0d39-4bd08dbd3fb3. ECC N/A (GeForce no tiene ECC).
- Driver: 595.91.07, CUDA 13.2, GSP 595.91.07. Persistence Mode Off.
- Reposo: 39–47 °C, 8–16 W (tope 80 W), memoria 6001 MHz, SM hasta 2100 MHz,
  sin throttling térmico ni de potencia activo, sin procesos en GPU.
- `dmesg` / journal (arranque 2026-11-16, 13 días): **cero errores Xid,
  cero «GPU has fallen off the bus», cero errores NVRM**, salvo 2 líneas
  `RmHandleDNotifierEvent: Failed to handle ACPI D-Notifier event,
  status=0x11` (~28 nov), un aviso ACPI sin relación con memoria. El driver
  no ve el fallo: sin ECC, la corrupción es silenciosa y solo se detecta
  verificando datos.
- Equipo: Dell G15 5511, service tag **H58V5R3**, BIOS 1.44.0 (2026-05-26).

## 2. Reproducción del fallo (frío, 43–47 °C)

| Prueba | Tamaño | Patrón | Temp. | Elementos malos | Bits malos |
| --- | --- | --- | --- | --- | --- |
| arange run1 | 0.25 GiB | arange int64 | 43–44 °C | 13,352 (0.0398 %) | 413,189 |
| arange run2 | 0.25 GiB | arange int64 | 44 °C | 14,027 (0.0418 %) | 413,645 |
| arange | 1.0 GiB | arange int64 | 44 °C | 42,449 (0.0316 %) | 1,369,495 |
| ceros | 0.25 GiB | 0 | 46 °C | 15,415 (0.0459 %) | 603,131 |
| unos | 0.25 GiB | -1 (todos bits 1) | 46–47 °C | 6,118 (0.0182 %) | 14,316 |
| aleatorio | 0.25 GiB | aleatorio (semilla 12345) | 46–47 °C | 15,108 (0.0450 %) | 308,266 |
| alt55 | 0.25 GiB | 0x5555… | 47 °C | 14,945 (0.0445 %) | 312,045 |
| altAA | 0.25 GiB | 0xAAAA… | 46–47 °C | 13,872 (0.0413 %) | 304,236 |
| walk | 0.25 GiB | walking-bits | 46–47 °C | 15,228 (0.0454 %) | 593,887 |

Referencias: hallazgo original 14,632 / 0.25 GiB y 51,140 / 1.0 GiB;
re-verificación post-campaña 14,784 / 54,553; confirmación C++ CUDA puro
5,945–5,962 / 256 MiB (otra métrica y otro proceso; mismo orden de magnitud).
Magi (GTX 1070), mismo código: **0 errores**. El patrón `unos` da menos
errores porque las páginas muertas (§3) leen -1, que coincide con lo escrito.

## 3. Mapa de direcciones: dos poblaciones, fallo generalizado

### 3a. Páginas muertas de 4 KiB (leen todo-unos)

15 (arange run1) a 18 (ceros/aleatorio/walk) páginas de 4 KiB por cada
0.25 GiB leen **todos sus 512 elementos como -1 (0xFFFF…FFFF)**, escribas lo
que escribas: 60–72 KiB muertos por cada 0.25 GiB. Offsets virtuales en la
corrida de ceros (bytes): 2,691,072; 2,953,216; 11,472,896; 92,475,392;
92,737,536; 100,732,928; 100,995,072; 109,645,824; 109,907,968; 118,427,648;
192,483,328; 192,745,472; 192,778,240; 192,794,624; 208,867,328; 209,129,472;
217,124,864; 217,387,008. Varias vienen en pares separados 256 KiB.

### 3b. Errores aislados de un solo elemento (bytes 4–5)

~5,700–6,200 por cada 0.25 GiB, repartidos en ~3,915 páginas de 4 KiB
(6.0 % de las páginas), 1–3 errores por página (mediana 2, máximo 3).
Afectan **solo los bits 32–47 (bytes 4–5 de cada palabra int64)**: con el
patrón ceros, fuera de las páginas muertas solo fallan los bits 32–39; con
el patrón unos, todos los errores están en los bits 32–47 (2.3 bits por
elemento). Los 32 bits bajos quedan intactos en estos errores (ej.: índice
8817, esperado 8817, leído 274877915761 = 8817 + 0x4000000000).

### 3c. Dispersos por toda la VRAM, no localizados

Histograma por bloques de 64 MiB en la corrida de 1.0 GiB (errores por
bloque de 64 MiB, de 0 a 1024 MiB):
`[2938, 1434, 1357, 3532, 3633, 2025, 4660, 4051, 1994, 4162, 1975, 3008,
512, 3584, 2560, 1024]` — los 16 bloques fallan. Los 8 tramos de 128 MiB
probados por separado dieron 8,532–8,702 errores cada uno (~0.051 %).
**No hay ningún tramo de 128 MiB limpio.**

### 3d. El fallo sigue a las páginas físicas, no a los offsets virtuales

- Dos corridas seguidas del mismo tamaño y proceso: Jaccard 0.788 (mismo
  mapa con ~10–20 % de variación).
- El primer cuarto de la corrida de 1.0 GiB vs la corrida de 0.25 GiB:
  Jaccard **0.000** (solo 4 índices en común): otra asignación, otro mapa.
- Los índices 9393/9457 del hallazgo original **no** fallaron en las
  corridas en frío de hoy, pero **sí** en las de patrones y chunks minutos
  después (9393, 9457, 11473, 13393, 15409… en los 8 chunks de 128 MiB).
- Reutilización secuencial del mismo tamaño reproduce casi el mismo mapa;
  4 chunks simultáneos de 256 MiB dan mapas distintos entre sí
  (12,555–13,316 errores cada uno).
- Conclusión: las páginas físicas malas son fijas, pero qué offset virtual
  las toca cambia con cada asignación. El mapa virtual no es estable entre
  procesos: no se puede fijar una «porción sana» desde CUDA.

## 4. Temperatura y reloj: sin dependencia

| Prueba | Temp. GPU | 0.25 GiB | 1.0 GiB |
| --- | --- | --- | --- |
| Frío (reposo) | 43–44 °C | 13,352 / 14,027 | 42,449 |
| Caliente (matmul 90 s, 79.85 W) | 68 °C → 63 °C | 14,128 | 53,514 (62 → 61 °C) |
| Frío tras 4 min de reposo | 46–47 °C | 14,812 | 54,405 |

El fallo existe a 43 °C y a 68 °C con la misma tasa (~0.04 %): **sin
dependencia de temperatura** (la variación entre corridas es por colocación
de la asignación, no por temperatura; el rango histórico de 1.0 GiB es
42,449–54,553 sin correlación con la temperatura).

Underclock (temporal, reversible, ya restaurado): `nvidia-smi -lmc 5000`
aceptado, pero el driver lo deja en **5501 MHz** (mínimo que admite; pedir
4001 MHz también queda en 5501 MHz — ver `prueba-vram-reloj-bajado.md`).
SM bloqueado a 1500 MHz para la prueba. Resultado CuPy 0.25 GiB a
5501 MHz: **15,055 errores** — sin mejora (dentro de la variación por
colocación). La réplica en C++ CUDA puro hecha en paralelo midió ~20 %
menos errores a 5501 MHz (4,940 vs 5,999 en 256 MiB; 20,106 vs 26,080 en
1.0 GiB), pero **las mismas direcciones siguen fallando**. Veredicto: el
underclock es a lo sumo un paliativo parcial y no devuelve fiabilidad.
Relojes restaurados y verificados al final: memoria 6001 MHz, SM 1740 MHz
en reposo.

## 5. Driver: vigente para lo instalado; actualizar no lo arreglaría

- Instalado: 595.91.07 (rama estable R595, 2026-08-03; incluye los parches
  del boletín de seguridad NVIDIA de septiembre 2026). Para los paquetes
  instalados (`nvidia-kernel-source-595-server-open`), apt no ofrece nada
  más nuevo en Ubuntu 26.04 (candidato = 595.91.07): **está vigente**.
- Existen versiones R595 más nuevas (595.99.02 en resolute-updates para el
  paquete no-server; 595.112.07 / 595.112.13 rama data-center, nov 2026) y
  ramas nuevas 610/615, pero ninguna es una actualización directa del
  paquete -server instalado; cambiar de sabor/rama sería un cambio mayor.
- ¿Podría ayudar una actualización? **Muy improbable**: el fallo se
  reproduce en C++ CUDA puro (sin CuPy ni JAX), depende de páginas físicas,
  incluye páginas enteras que leen todo-unos y corrupción confinada a los
  bytes 4–5. Es firma de hardware (celdas/chip GDDR6 o su canal), no de
  driver. Actualizar solo reordenaría qué offsets virtuales tocan las
  páginas malas. No se instaló nada.

## 6. Veredicto

**Defecto físico de la VRAM, generalizado (no localizado).** ~0.04 % de los
elementos int64 fallan en cualquier tramo de 128 MiB; 15–18 páginas muertas
de 4 KiB + ~6,000 errores aislados de bytes 4–5 por cada 0.25 GiB; sin
dependencia de temperatura; underclock sin efecto fiable; sin errores Xid
(el driver no lo ve: sin ECC, la corrupción es silenciosa). Esto explica
todos los síntomas del smoke de HAL: checksums NaN en CuPy, DGEMM con error
relativo 1.36e-08, `REDZONE CHECK FAILED` en el autotune de XLA/JAX y el
bloqueo de CuPy SVD. Ningún número GPU de HAL es fiable sin verificación
por checksum.

## 7. Recomendación

1. **Duelo GPU contra GPU (GTX 1070 vs RTX 3050): NO VIABLE**, tampoco
   recortando a una «porción sana» ni con underclock: no hay porción sana
   (todos los tramos de 128 MiB fallan ~0.05 %) y el mapa físico cambia con
   cada asignación. La comparativa sigue bloqueada.
2. **Reparación**: modelo de 2021 (G15 5511); la garantía estándar de Dell
   (1 año) está casi seguro expirada — verificar con el service tag
   **H58V5R3** en dell.com/support (la nota paralela
   `prueba-vram-reloj-bajado.md` ya lo da por expirado, sin revisar contra
   Dell). La GPU va soldada a la placa: la reparación sería cambio de placa
   base (coste alto) o cambio de chip GDDR6 en taller especializado (sin
   garantía de éxito). No invertir sin presupuesto previo y sin la decisión
   de Francisco.
3. **Driver**: no actualizar con la esperanza de corregir el fallo; si se
   actualiza, que sea por mantenimiento general, con su aprobación.
4. **Uso de HAL**: la GPU sigue sirviendo para pantalla (sus 3 monitores).
   Para cómputo, HAL aporta solo su pata CPU (como en la campaña: 14 JSON,
   0 fallos de checksum). No usar la GPU para cálculo numérico sin
   verificación por checksum.
5. Confirmación independiente opcional (no necesaria: el diagnóstico es
   concluyente): un memtest de VRAM (p. ej. memtest_vulkan o CUDA memtest)
   solo añadiría números, no cambiaría el veredicto.
