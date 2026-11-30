// Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
// FD + Newton, tridiagonal (Thomas) solve. Reference method, Fase 1.
// Usage: bratu <lambda> <N> <reps>
// Prints one JSON object on stdout.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <limits>
#include <vector>

// JSON number: finite -> %.17g, otherwise null (NaN/inf are not valid JSON).
static void jnum(double v) {
    if (std::isfinite(v)) std::printf("%.17g", v);
    else std::printf("null");
}

static double beta_for_lambda(double lam) {
    if (lam == 1.0) return 0.758582299525377;
    if (lam == 2.0) return 1.178775526938701;
    if (lam == 3.5) return 2.275926831419173;
    return NAN; // no closed-form beta (lam >= lam_c: no solution)
}

static double u_exact(double x, double beta) {
    return -2.0 * std::log(std::cosh(beta * (x - 0.5)) / std::cosh(beta * 0.5));
}

// One Newton solve from u=0. Returns updates applied; residual in res_out.
static int solve_bratu(double lam, int n, double tol, int maxit,
                       std::vector<double> &u, double &res_out) {
    const double h = 1.0 / (n + 1);
    const double h2 = h * h;
    std::vector<double> F(n), cp(n), dp(n);
    std::fill(u.begin(), u.end(), 0.0);
    int it = 0;
    double res = 0.0;
    for (it = 0; it < maxit; it++) {
        res = 0.0;
        for (int i = 0; i < n; i++) {
            double um = (i == 0) ? 0.0 : u[i - 1];
            double up = (i == n - 1) ? 0.0 : u[i + 1];
            double f = (um - 2.0 * u[i] + up) / h2 + lam * std::exp(u[i]);
            F[i] = f;
            double af = std::fabs(f);
            // NaN: las comparaciones con NaN son falsas y el max lo
            // ignoraria (res quedaria 0 -> falso "convergido").
            if (std::isnan(af)) res = std::numeric_limits<double>::infinity();
            else if (af > res) res = af;
        }
        if (res < tol) break;
        // Thomas: J du = -F, J = tridiag(1/h2, -2/h2 + lam*exp(u_i), 1/h2)
        double b0 = -2.0 / h2 + lam * std::exp(u[0]);
        cp[0] = (1.0 / h2) / b0;
        dp[0] = -F[0] / b0;
        for (int i = 1; i < n; i++) {
            double bi = -2.0 / h2 + lam * std::exp(u[i]);
            double m = bi - (1.0 / h2) * cp[i - 1];
            if (i < n - 1) cp[i] = (1.0 / h2) / m;
            dp[i] = (-F[i] - (1.0 / h2) * dp[i - 1]) / m;
        }
        for (int i = n - 2; i >= 0; i--) dp[i] -= cp[i] * dp[i + 1];
        for (int i = 0; i < n; i++) u[i] += dp[i];
    }
    res_out = res;
    return it;
}

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <lambda> <N> <reps>\n", argv[0]); return 2; }
    double lam = std::atof(argv[1]);
    int n = std::atoi(argv[2]);
    int reps = std::atoi(argv[3]);
    double beta = beta_for_lambda(lam);
    std::vector<double> u(n), times(reps);
    double res = 0.0;
    int it = 0;
    auto now_s = []() {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    it = solve_bratu(lam, n, 1e-10, 50, u, res); // warmup, untimed
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        it = solve_bratu(lam, n, 1e-10, 50, u, res);
        times[r] = now_s() - t0;
    }
    bool converged = (res < 1e-10);
    double h = 1.0 / (n + 1);
    double checksum = 0.0, umax = 0.0, maxerr = 0.0;
    bool have_exact = !std::isnan(beta);
    bool any_nan = false;
    for (int i = 0; i < n; i++) {
        if (std::isnan(u[i])) any_nan = true;
        checksum += u[i];
        if (u[i] > umax) umax = u[i];
        if (have_exact) {
            double e = std::fabs(u[i] - u_exact((i + 1) * h, beta));
            if (e > maxerr) maxerr = e;
        }
    }
    if (any_nan) { umax = NAN; checksum = NAN; maxerr = NAN; }
    std::printf("{\"language\": \"C++\", \"lambda\": ");
    jnum(lam);
    std::printf(", \"N\": %d, \"tol\": 1e-10, \"maxit\": 50, \"reps\": %d, \"times_s\": [", n, reps);
    for (int r = 0; r < reps; r++) { if (r) std::printf(", "); jnum(times[r]); }
    std::printf("], \"iterations\": %d, \"residual\": ", it);
    jnum(res);
    std::printf(", \"converged\": %s, ", converged ? "true" : "false");
    if (have_exact) {
        std::printf("\"max_abs_err\": "); jnum(maxerr);
        std::printf(", \"umax\": "); jnum(umax);
        std::printf(", \"umax_exact\": "); jnum(2.0 * std::log(std::cosh(beta * 0.5)));
        std::printf(", ");
    } else {
        std::printf("\"max_abs_err\": null, \"umax\": "); jnum(umax);
        std::printf(", \"umax_exact\": null, ");
    }
    std::printf("\"checksum\": "); jnum(checksum); std::printf("}\n");
    return 0;
}
