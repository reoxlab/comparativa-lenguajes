/* N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
   Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
   Uso: nbody <ic_file> <eps> <dt> <steps> <reps>
   El archivo de CI tiene lineas "# ..." y una linea por cuerpo:
   m x y z vx vy vz. Imprime un objeto JSON en stdout. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int N;
static double *m, *x, *v, *a, *x0, *v0;
static double eps, eps2;

static void accel(const double *xx, double *aa) {
    for (int i = 0; i < 3 * N; i++) aa[i] = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double dx0 = xx[3*j+0] - xx[3*i+0];
            double dx1 = xx[3*j+1] - xx[3*i+1];
            double dx2 = xx[3*j+2] - xx[3*i+2];
            double r2 = dx0*dx0 + dx1*dx1 + dx2*dx2 + eps2;
            double inv_r = 1.0 / sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double si = m[j] * inv_r3; /* G = 1 */
            double sj = m[i] * inv_r3;
            aa[3*i+0] += si * dx0; aa[3*i+1] += si * dx1; aa[3*i+2] += si * dx2;
            aa[3*j+0] -= sj * dx0; aa[3*j+1] -= sj * dx1; aa[3*j+2] -= sj * dx2;
        }
    }
}

static double energy(const double *xx, const double *vv) {
    double ke = 0.0, pe = 0.0;
    for (int i = 0; i < N; i++)
        ke += 0.5 * m[i] * (vv[3*i+0]*vv[3*i+0] + vv[3*i+1]*vv[3*i+1] + vv[3*i+2]*vv[3*i+2]);
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double dx0 = xx[3*j+0] - xx[3*i+0];
            double dx1 = xx[3*j+1] - xx[3*i+1];
            double dx2 = xx[3*j+2] - xx[3*i+2];
            double r = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2 + eps2);
            pe -= m[i] * m[j] / r; /* G = 1 */
        }
    }
    return ke + pe;
}

/* Un paso KDK con dt; supone a = accel(x) ya calculado. */
static void step(double dt) {
    for (int i = 0; i < 3 * N; i++) v[i] += a[i] * (dt * 0.5);
    for (int i = 0; i < 3 * N; i++) x[i] += v[i] * dt;
    accel(x, a);
    for (int i = 0; i < 3 * N; i++) v[i] += a[i] * (dt * 0.5);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int read_ic(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "no puedo abrir %s\n", path); return -1; }
    char line[1024];
    int n = 0, cap = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        if (n == cap) {
            cap = cap ? cap * 2 : 16;
            m = realloc(m, cap * sizeof(double));
            x = realloc(x, 3 * cap * sizeof(double));
            v = realloc(v, 3 * cap * sizeof(double));
        }
        if (sscanf(line, "%lf %lf %lf %lf %lf %lf %lf",
                   &m[n], &x[3*n+0], &x[3*n+1], &x[3*n+2],
                   &v[3*n+0], &v[3*n+1], &v[3*n+2]) == 7) n++;
    }
    fclose(f);
    N = n;
    return n;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "uso: %s <ic_file> <eps> <dt> <steps> <reps>\n", argv[0]); return 2; }
    eps = atof(argv[2]); eps2 = eps * eps;
    double dt = atof(argv[3]);
    int steps = atoi(argv[4]);
    int reps = atoi(argv[5]);
    if (read_ic(argv[1]) <= 0) return 2;
    a = malloc(3 * N * sizeof(double));
    x0 = malloc(3 * N * sizeof(double));
    v0 = malloc(3 * N * sizeof(double));
    memcpy(x0, x, 3 * N * sizeof(double));
    memcpy(v0, v, 3 * N * sizeof(double));
    double E0 = energy(x, v);
    double *times = malloc(reps * sizeof(double));
    double E1 = E0, closure = 0.0, checksum = 0.0;
    /* calentamiento: 10 pasos sin medir */
    memcpy(x, x0, 3 * N * sizeof(double));
    memcpy(v, v0, 3 * N * sizeof(double));
    accel(x, a);
    for (int s = 0; s < 10; s++) step(dt);
    for (int r = 0; r < reps; r++) {
        memcpy(x, x0, 3 * N * sizeof(double));
        memcpy(v, v0, 3 * N * sizeof(double));
        accel(x, a);
        double t0 = now_s();
        for (int s = 0; s < steps; s++) step(dt);
        times[r] = now_s() - t0;
        E1 = energy(x, v);
    }
    if (N == 2) {
        for (int i = 0; i < 3 * N; i++) {
            double d = fabs(x[i] - x0[i]);
            if (d > closure) closure = d;
        }
    }
    for (int i = 0; i < 3 * N; i++) checksum += x[i];
    checksum += E1;
    double drift = fabs(E1 - E0) / fabs(E0);
    printf("{\"language\": \"C\", \"N\": %d, \"steps\": %d, \"dt\": %.17g, \"eps\": %.17g, \"reps\": %d, \"times_s\": [",
           N, steps, dt, eps, reps);
    for (int r = 0; r < reps; r++) printf("%s%.17g", r ? ", " : "", times[r]);
    printf("], \"E_initial\": %.17g, \"E_final\": %.17g, \"rel_drift\": %.17g, ",
           E0, E1, drift);
    if (N == 2) printf("\"closure_err\": %.17g, ", closure);
    else printf("\"closure_err\": null, ");
    printf("\"checksum\": %.17g}\n", checksum);
    return 0;
}
