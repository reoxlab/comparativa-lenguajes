# N-cuerpos / Kepler — Serie comparativa de lenguajes, problema de VELOCIDAD (HAL)

Decisión de Francisco 2026-11-29 17:45. Bratu queda SOLO como verificación;
este es el problema de velocidad.

## Método

Integrador **velocity Verlet** (KDK: kick-drift-kick), simpléctico, 2º orden,
paso fijo dt. Fuerza gravitacional directa O(N²), sin aproximaciones
(sin árbol, sin PM): cada par se calcula.

- Unidades: G = 1. Masas iguales m_i = 1/N (masa total 1).
- Aceleración: a_i = Σ_j G·m_j·(x_j − x_i) / (|x_j − x_i|² + ε²)^{3/2}, j≠i
  (suavizado de Plummer ε; ε = 0.01 en la corrida de velocidad, ε = 0 en
  las verificaciones de Kepler de 2 cuerpos).
- Energía: E = Σ ½·m·|v|² − Σ_{i<j} G·m_i·m_j / sqrt(|dx|² + ε²)
  (con el mismo ε de la corrida). Se reporta deriva relativa
  |E_final − E_inicial| / |E_inicial|.

## Condiciones iniciales (idénticas en los 7 lenguajes)

Se generan UNA vez con `gen_ic.py` (numpy, semilla 12345) y se guardan en
archivos de texto que todos los lenguajes leen. Ningún lenguaje genera
sus propias CI con su RNG (eso haría las CI distintas).

- **Velocidad: `ic_n1024.txt`, N = 1024.** Posiciones uniformes en la
  esfera unidad (rechazo); velocidades gaussianas; momento neto restado
  y baricentro centrado; velocidades reescaladas a equilibrio virial
  2K/|U| = 1 (U con el mismo ε = 0.01 de la corrida). Masas m = 1/1024.
- **Kepler r=1: `ic_kepler_r1.txt`, N = 2.** m = 0.5 cada uno, en
  (−0.5,0,0) y (0.5,0,0), v = (0,∓0.5,0) y (0,±0.5,0): separación 1,
  ω = 1, período T = 2π.
- **Kepler r=4: `ic_kepler_r4.txt`, N = 2.** m = 0.5 cada uno, en
  (−2,0,0) y (2,0,0), v = (0,∓0.25,0) y (0,±0.25,0): separación 4,
  ω = 1/8, período T = 16π. Cociente de períodos 8 = 4^{3/2} (Kepler III).

Formato de los archivos: líneas `#` de comentario con N, G, ε, semilla y
receta; luego una línea por cuerpo: `m x y z vx vy vz` (17 cifras).

## Parámetros de la corrida de velocidad

- **N = 1024 cuerpos, pasos = 1000, dt = 0.001** (tiempo total T = 1.0,
  ~1 tiempo de cruce). Fijados tras el piloto del 2026-11-29 (ver abajo):
  el tiempo por repetición queda en segundos en los lenguajes compilados
  y en decenas de segundos en los interpretados, dominando sobre el
  arranque del intérprete y el ruido.
- Calentamiento: 10 pasos sin medir (misma ruta de código), luego
  **7 repeticiones** medidas en proceso, cada una desde las mismas CI.
- Verificación de la corrida de velocidad: deriva energética relativa
  (reportada por lenguaje) + checksum de posiciones finales.

## Verificación de Kepler (no temporizada, por lenguaje)

- r=1: integrar exactamente un período (pasos = 6283, dt = 2π/6283):
  error de cierre |x_final − x_inicial| (órbita cerrada) y deriva
  energética. Con ε = 0 (Kepler exacto).
- r=4: integrar exactamente un período (pasos = 50265, dt = 16π/50265):
  mismo chequeo + cociente de períodos medido T4/T1 = 8
  (se verifica que el integrador reproduce Kepler III).

## Metodología (igual que v2)

- Solo HAL. Un solo hilo (método serial); OMP_NUM_THREADS=1 en
  Python/Octave. Pausa térmica HAL antes de cada corrida (<55 °C o 45 s).
- Mediana de 7 reps + IC 95% por bootstrap (10 000 remuestreos, semilla
  12345). LOC, complejidad 1–5 y tiempo de desarrollo (agente, h) como
  en Bratu. Compiladores y flags iguales que en Bratu.

## Lecciones de Wolfram (2026-11-29, 3 intentos hasta que funcionó)

- **Notación 'e' de C:** ToExpression("6.5e-05") = 6.5*e − 5 (e es un
  símbolo; Wolfram usa `*^`). Los 2 tokens con `e-05` del archivo de CI
  se volvían simbólicos y desempaquetaban todo. Se convierte 'e' → '*^'
  antes de parsear (parseNum).
- **Map no empaqueta:** la salida de Map hay que empaquetarla explícita
  con Developer`ToPackedArray (si no, todo va 100x más lento, GB de RAM).
- **Outer desempaqueta:** Outer[Subtract, ...] en N=1024 tarda 0.17 s y
  devuelve lista no empaquetada. Diferencias por pares con
  ConstantArray/Transpose (empaquetado, 25x más rápido; accel 0.66 s →
  0.035 s por paso).
- **Infinity y SparseArray desempaquetan:** la diagonal no se fija con
  Infinity (símbolo) ni con DiagonalMatrix (SparseArray), sino con
  Do[r2[[i,i]] = 1e100, ...] (asignación Part, 1.4 ms, empaquetado).
  (1e100)^(-3/2) = 1e-150, finito; dx diagonal = 0 de todos modos.
- **Power con exponente fraccionario:** se usa 1/Sqrt[r2] al cubo, como
  en C/C++/Fortran/Cython.
- **Mensajes a stdout:** los warnings (p. ej. munfl) van a stdout y
  corrompen el JSON; Off[General::munfl] al inicio del script.
- Con todo empaquetado: kep1 0.25 s, kep4 1.95 s, n1024x20 0.92 s
  (20 pasos → ~46 ms/paso → 1000 pasos ≈ 46 s/rep).

## Piloto (2026-11-29, HAL, N=1024, dt=0.001, eps=0.01)

- C (gcc -O3 -march=native): 100 pasos en 0.2195 s → **2.20 ms/paso** →
  1000 pasos ≈ **2.2 s** por repetición.
- Python (intel-python, numpy vectorizado): 20 pasos en 1.309 s →
  **65.4 ms/paso** → 1000 pasos ≈ **65 s** por repetición.
- Deriva energética relativa: C 7.7e-07 (100 pasos), Python 2.3e-07
  (20 pasos); E_inicial coincide entre C y Python a 1.7e-14
  (−0.29785716417247): ambas implementaciones calculan lo mismo.
- Pasos = 1000 fijados: C queda en segundos (2.2 s, domina sobre el
  arranque y el ruido), Python en ~65 s/rep; la campaña completa
  (7 lenguajes × 7 reps) queda en decenas de minutos, aceptable.
  Tiempo total físico T = 1.0 (~1 tiempo de cruce).
