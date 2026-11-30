#!/bin/bash
# Bratu campaign driver — HAL only. Builds + runs all variants (except Wolfram,
# which runs as reox from the VM via hal-reox; see WORKLOG.md).
# Usage: ./run_campaign.sh  (from /home/rixuko/comparativa-lenguajes/bratu)
# NOTE: no `set -u`/`set -e`: oneAPI setvars.sh references unset variables and
# would abort the shell under `set -u` (verificado 2026-11-29: el driver moría
# justo en el `source setvars.sh`). Cada paso registra su propio estado.
W=/home/rixuko/comparativa-lenguajes/bratu
cd "$W" || exit 1
mkdir -p results_raw
LOG=results_raw/campaign.log
echo "=== Bratu campaign HAL $(date -Is) ===" | tee "$LOG"
INTELPY=/home/rixuko/.conda/envs/intel-python/bin/python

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

# --- versions ---
{
  echo "== gcc: $(gcc --version | head -1)"
  echo "== g++: $(g++ --version | head -1)"
  echo "== gfortran: $(gfortran --version | head -1)"
  echo "== octave: $(octave --version | head -1)"
  echo "== python-intel: $($INTELPY -c 'import sys, numpy, scipy, Cython; print(sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "cython", Cython.__version__)')"
} > results_raw/versions.txt 2>&1
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
{
  echo "== icx: $(icx --version 2>&1 | head -1)"
  echo "== icpx: $(icpx --version 2>&1 | head -1)"
  echo "== ifx: $(ifx --version 2>&1 | head -1)"
} >> results_raw/versions.txt 2>&1
cat results_raw/versions.txt | tee -a "$LOG"

# --- builds ---
build c-gcc       gcc -O3 -march=native -o bratu-c-gcc bratu.c -lm
build c-icx       icx -O3 -xHost -o bratu-c-icx bratu.c -lm
build cpp-gxx     g++ -O3 -march=native -o bratu-cpp-gxx bratu.cpp
build cpp-icpx    icpx -O3 -xHost -o bratu-cpp-icpx bratu.cpp
build f-gfortran  gfortran -O3 -march=native -o bratu-f-gfortran bratu.f90
build f-ifx       ifx -O3 -xHost -o bratu-f-ifx bratu.f90
build cython      env CC=gcc CFLAGS="-O3 -march=native" "$INTELPY" setup_cython.py build_ext --inplace

# --- timed runs: lam=2.0, N=200 and N=2000, 7 reps ---
for v in c-gcc c-icx cpp-gxx cpp-icpx f-gfortran f-ifx; do
  [ -x "bratu-$v" ] || { echo "[skip] $v (no binario)" | tee -a "$LOG"; continue; }
  run_timed "$v-N200"   "./bratu-$v" 2.0 200 7
  run_timed "$v-N2000"  "./bratu-$v" 2.0 2000 7
  run_timed "$v-lam1"   "./bratu-$v" 1.0 200 1
  run_timed "$v-lam35"  "./bratu-$v" 3.5 200 1
  run_timed "$v-lam36"  "./bratu-$v" 3.6 200 1
done

export OMP_NUM_THREADS=1
run_timed python-N200   "$INTELPY" bratu.py 2.0 200 7
run_timed python-N2000  "$INTELPY" bratu.py 2.0 2000 7
run_timed python-lam1   "$INTELPY" bratu.py 1.0 200 1
run_timed python-lam35  "$INTELPY" bratu.py 3.5 200 1
run_timed python-lam36  "$INTELPY" bratu.py 3.6 200 1

run_timed octave-N200   octave --no-gui --quiet bratu.m 2.0 200 7
run_timed octave-N2000  octave --no-gui --quiet bratu.m 2.0 2000 7
run_timed octave-lam1   octave --no-gui --quiet bratu.m 1.0 200 1
run_timed octave-lam35  octave --no-gui --quiet bratu.m 3.5 200 1
run_timed octave-lam36  octave --no-gui --quiet bratu.m 3.6 200 1

[ -f bratu_cy.cpython-311-x86_64-linux-gnu.so ] || [ -f bratu_cy*.so ] && {
  run_timed cython-N200   "$INTELPY" bratu_cy_run.py 2.0 200 7
  run_timed cython-N2000  "$INTELPY" bratu_cy_run.py 2.0 2000 7
  run_timed cython-lam1   "$INTELPY" bratu_cy_run.py 1.0 200 1
  run_timed cython-lam35  "$INTELPY" bratu_cy_run.py 3.5 200 1
  run_timed cython-lam36  "$INTELPY" bratu_cy_run.py 3.6 200 1
}

echo "=== campaign done $(date -Is) ===" | tee -a "$LOG"
ls -la results_raw/ | tee -a "$LOG"
