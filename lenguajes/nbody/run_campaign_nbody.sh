#!/bin/bash
# N-cuerpos / Kepler campaign driver — HAL only. Builds + runs all variants
# (except Wolfram, which runs as reox from the VM via hal-reox).
# Usage: ./run_campaign_nbody.sh (from /home/rixuko/comparativa-lenguajes/bratu)
# NOTE: no `set -u`/`set -e`: oneAPI setvars.sh references unset variables
# and would abort the shell under `set -u`.
W=/home/rixuko/comparativa-lenguajes/bratu
cd "$W" || exit 1
mkdir -p results_raw
LOG=results_raw/campaign-nbody.log
echo "=== N-body campaign HAL $(date -Is) ===" | tee "$LOG"
INTELPY=/home/rixuko/.conda/envs/intel-python/bin/python
DT1=$(python3 -c "import math; print(f'{2*math.pi/6283:.17g}')")
DT4=$(python3 -c "import math; print(f'{16*math.pi/50265:.17g}')")
echo "DT1 (2pi/6283) = $DT1 ; DT4 (16pi/50265) = $DT4" | tee -a "$LOG"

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

build() { # build <name> <cmd...>
  local name="$1"; shift
  echo "[build] $name: $*" | tee -a "$LOG"
  if "$@" >> "$LOG" 2>&1; then echo "[build] $name OK" | tee -a "$LOG";
  else echo "[build] $name FAILED" | tee -a "$LOG"; fi
}

# --- builds ---
build nbody-c-gcc      gcc -O3 -march=native -o nbody-c-gcc nbody.c -lm
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
build nbody-c-icx      icx -O3 -xHost -o nbody-c-icx nbody.c -lm
build nbody-cpp-gxx    g++ -O3 -march=native -o nbody-cpp-gxx nbody.cpp
build nbody-cpp-icpx   icpx -O3 -xHost -o nbody-cpp-icpx nbody.cpp
build nbody-f-gfortran gfortran -O3 -march=native -o nbody-f-gfortran nbody.f90
build nbody-f-ifx      ifx -O3 -xHost -o nbody-f-ifx nbody.f90
build nbody-cython     env CC=gcc CFLAGS="-O3 -march=native" "$INTELPY" setup_nbody.py build_ext --inplace

# --- velocidad: N=1024, 1000 pasos, dt=0.001, eps=0.01, 7 reps ---
for v in c-gcc c-icx cpp-gxx cpp-icpx f-gfortran f-ifx; do
  [ -x "nbody-$v" ] || { echo "[skip] $v (no binario)" | tee -a "$LOG"; continue; }
  run_timed "nb-$v-n1024" "./nbody-$v" ic_n1024.txt 0.01 0.001 1000 7
  run_timed "nb-$v-kep1"  "./nbody-$v" ic_kepler_r1.txt 0 "$DT1" 6283 1
  run_timed "nb-$v-kep4"  "./nbody-$v" ic_kepler_r4.txt 0 "$DT4" 50265 1
done

export OMP_NUM_THREADS=1
run_timed nb-python-n1024 "$INTELPY" nbody.py ic_n1024.txt 0.01 0.001 1000 7
run_timed nb-python-kep1  "$INTELPY" nbody.py ic_kepler_r1.txt 0 "$DT1" 6283 1
run_timed nb-python-kep4  "$INTELPY" nbody.py ic_kepler_r4.txt 0 "$DT4" 50265 1

run_timed nb-octave-n1024 octave --no-gui --quiet nbody.m ic_n1024.txt 0.01 0.001 1000 7
run_timed nb-octave-kep1  octave --no-gui --quiet nbody.m ic_kepler_r1.txt 0 "$DT1" 6283 1
run_timed nb-octave-kep4  octave --no-gui --quiet nbody.m ic_kepler_r4.txt 0 "$DT4" 50265 1

[ -f nbody_cy*.so ] && {
  run_timed nb-cython-n1024 "$INTELPY" nbody_cy_run.py ic_n1024.txt 0.01 0.001 1000 7
  run_timed nb-cython-kep1  "$INTELPY" nbody_cy_run.py ic_kepler_r1.txt 0 "$DT1" 6283 1
  run_timed nb-cython-kep4  "$INTELPY" nbody_cy_run.py ic_kepler_r4.txt 0 "$DT4" 50265 1
}

echo "=== nbody campaign done $(date -Is) ===" | tee -a "$LOG"
ls -la results_raw/nb-*.json | tee -a "$LOG"
