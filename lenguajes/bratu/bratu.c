/* Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
   FD + Newton, tridiagonal (Thomas) solve. Reference method, Fase 1.
   Usage: bratu <lambda> <N> <reps>
   Prints one JSON object on stdout. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* JSON number: finite -> %.17g, otherwise null (NaN/inf are not valid JSON). */
static void jnum(double v) {
    if (isfinite(v)) printf("%.17g", v);
    else printf("null");
}

static double beta_for_lambda(double lam) {
    if (lam == 1.0) return 0.758582299525377;
    if (lam == 2.0) return 1.178775526938701;
    if (lam == 3.5) return 2.275926831419173;
    return NAN; /* no closed-form beta (lam >= lam_c: no solution) */
}

static double u_exact(double x, double beta) {
    return -2.0 * log(cosh(beta * (x - 0.5)) / cosh(beta * 0.5));
}

/* One Newton solve from u=0. Returns updates applied; residual in res_out. */
static int solve_bratu(double lam, int n, double tol, int maxit,
                       double *u, double *res_out) {
    const double h = 1.0 / (n + 1);
    const double h2 = h * h;
    double *F = malloc(n * sizeof(double));
    double *cp = malloc(n * sizeof(double));
    double *dp = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) u[i] = 0.0;
    int it = 0;
    double res = 0.0;
    for (it = 0; it < maxit; it++) {
        res = 0.0;
        for (int i = 0; i < n; i++) {
            double um = (i == 0) ? 0.0 : u[i - 1];
            double up = (i == n - 1) ? 0.0 : u[i + 1];
            double f = (um - 2.0 * u[i] + up) / h2 + lam * exp(u[i]);
            F[i] = f;
            double af = fabs(f);
            /* NaN: las comparaciones con NaN son falsas y el max lo
               ignoraria (res quedaria 0 -> falso "convergido"). */
            if (isnan(af)) res = INFINITY;
            else if (af > res) res = af;
        }
        if (res < tol) break;
        /* Thomas: J du = -F, J = tridiag(1/h2, -2/h2 + lam*exp(u_i), 1/h2) */
        double b0 = -2.0 / h2 + lam * exp(u[0]);
        cp[0] = (1.0 / h2) / b0;
        dp[0] = -F[0] / b0;
        for (int i = 1; i < n; i++) {
            double bi = -2.0 / h2 + lam * exp(u[i]);
            double m = bi - (1.0 / h2) * cp[i - 1];
            if (i < n - 1) cp[i] = (1.0 / h2) / m;
            dp[i] = (-F[i] - (1.0 / h2) * dp[i - 1]) / m;
        }
        for (int i = n - 2; i >= 0; i--) dp[i] -= cp[i] * dp[i + 1];
        for (int i = 0; i < n; i++) u[i] += dp[i];
    }
    free(F); free(cp); free(dp);
    *res_out = res;
    return it;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <lambda> <N> <reps>\n", argv[0]); return 2; }
    double lam = atof(argv[1]);
    int n = atoi(argv[2]);
    int reps = atoi(argv[3]);
    double beta = beta_for_lambda(lam);
    double *u = malloc(n * sizeof(double));
    double *times = malloc(reps * sizeof(double));
    double res = 0.0;
    int it = 0;
    it = solve_bratu(lam, n, 1e-10, 50, u, &res); /* warmup, untimed */
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        it = solve_bratu(lam, n, 1e-10, 50, u, &res);
        times[r] = now_s() - t0;
    }
    int converged = (res < 1e-10);
    double h = 1.0 / (n + 1);
    double checksum = 0.0, umax = 0.0, maxerr = 0.0;
    int have_exact = !isnan(beta);
    int any_nan = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(u[i])) any_nan = 1;
        checksum += u[i];
        if (u[i] > umax) umax = u[i];
        if (have_exact) {
            double e = fabs(u[i] - u_exact((i + 1) * h, beta));
            if (e > maxerr) maxerr = e;
        }
    }
    if (any_nan) { umax = NAN; checksum = NAN; maxerr = NAN; }
    printf("{\"language\": \"C\", \"lambda\": ");
    jnum(lam);
    printf(", \"N\": %d, \"tol\": 1e-10, \"maxit\": 50, \"reps\": %d, \"times_s\": [", n, reps);
    for (int r = 0; r < reps; r++) { if (r) printf(", "); jnum(times[r]); }
    printf("], \"iterations\": %d, \"residual\": ", it);
    jnum(res);
    printf(", \"converged\": %s, ", converged ? "true" : "false");
    if (have_exact) {
        printf("\"max_abs_err\": "); jnum(maxerr);
        printf(", \"umax\": "); jnum(umax);
        printf(", \"umax_exact\": "); jnum(2.0 * log(cosh(beta * 0.5)));
        printf(", ");
    } else {
        printf("\"max_abs_err\": null, \"umax\": "); jnum(umax);
        printf(", \"umax_exact\": null, ");
    }
    printf("\"checksum\": "); jnum(checksum); printf("}\n");
    free(u); free(times);
    return 0;
}
