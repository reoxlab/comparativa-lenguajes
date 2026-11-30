#!/bin/bash
# Campaña Numba (variante adicional de Python) — HAL only.
# N-cuerpos/Kepler (velocidad) + Bratu (solo verificacion).
# Uso: ./run_numba.sh (desde /home/rixuko/comparativa-lenguajes/bratu)
W=/home/rixuko/comparativa-lenguajes/bratu
cd "$W" || exit 1
mkdir -p results_raw
LOG=results_raw/campaign-numba.log
echo "=== Numba campaign HAL $(date -Is) ===" | tee "$LOG"
INTELPY=/home/rixuko/.conda/envs/intel-python/bin/python
export OMP_NUM_THREADS=1
DT1=$(python3 -c "import math; print(f'{2*math.pi/6283:.17g}')")
DT4=$(python3 -c "import math; print(f'{16*math.pi/50265:.17g}')")
echo "DT1 = $DT1 ; DT4 = $DT4" | tee -a "$LOG"

check_temp() {
  local waited=0
  while true; do
    local tmax=0
    for f in /sys/class/thermal/thermal_zone*/temp; do
      local t; t=$(cat "$f" 2>/dev/null || echo 0)
      [ "$t" -gt "$tmax" ] && tmax=$t
    done
    tmax=$((tmax / 1000))
    if [ "$tmax" -lt 55 ] || [ "$waited" -ge 45 ]; then
      echo "[temp] max ${tmax}C (waited ${waited}s)" | tee -a "$LOG"
      return 0
    fi
    sleep 5; waited=$((waited + 5))
  done
}

run_timed() { # run_timed <name> <cmd...>
  local name="$1"; shift
  check_temp
  echo "[run] $name: $*" | tee -a "$LOG"
  "$@" > "results_raw/${name}.json" 2> "results_raw/${name}.err"
  local rc=$?
  echo "[run] $name exit=$rc bytes=$(wc -c < "results_raw/${name}.json" 2>/dev/null || echo 0)" | tee -a "$LOG"
}

# --- velocidad: N=1024, 1000 pasos, dt=0.001, eps=0.01, 7 reps ---
run_timed nb-numba-n1024 "$INTELPY" nbody_numba.py ic_n1024.txt 0.01 0.001 1000 7
run_timed nb-numba-kep1  "$INTELPY" nbody_numba.py ic_kepler_r1.txt 0 "$DT1" 6283 1
run_timed nb-numba-kep4  "$INTELPY" nbody_numba.py ic_kepler_r4.txt 0 "$DT4" 50265 1

# --- Bratu verificacion: lam=2.0 N=200 y N=2000, 7 reps; chequeos lam 1.0/3.5/3.6 ---
run_timed numba-N200  "$INTELPY" bratu_numba.py 2.0 200 7
run_timed numba-N2000 "$INTELPY" bratu_numba.py 2.0 2000 7
run_timed numba-lam1  "$INTELPY" bratu_numba.py 1.0 200 1
run_timed numba-lam35 "$INTELPY" bratu_numba.py 3.5 200 1
run_timed numba-lam36 "$INTELPY" bratu_numba.py 3.6 200 1

echo "=== numba campaign done $(date -Is) ===" | tee -a "$LOG"
ls -la results_raw/nb-numba-*.json results_raw/numba-*.json | tee -a "$LOG"
