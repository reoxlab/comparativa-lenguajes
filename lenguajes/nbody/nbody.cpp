// N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
// Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
// Uso: nbody <ic_file> <eps> <dt> <steps> <reps>
// Imprime un objeto JSON en stdout.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int N;
static std::vector<double> m, x, v, a, x0, v0;
static double eps, eps2;

static void accel(const std::vector<double> &xx, std::vector<double> &aa) {
    std::fill(aa.begin(), aa.end(), 0.0);
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double dx0 = xx[3*j+0] - xx[3*i+0];
            double dx1 = xx[3*j+1] - xx[3*i+1];
            double dx2 = xx[3*j+2] - xx[3*i+2];
            double r2 = dx0*dx0 + dx1*dx1 + dx2*dx2 + eps2;
            double inv_r = 1.0 / std::sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double si = m[j] * inv_r3; // G = 1
            double sj = m[i] * inv_r3;
            aa[3*i+0] += si * dx0; aa[3*i+1] += si * dx1; aa[3*i+2] += si * dx2;
            aa[3*j+0] -= sj * dx0; aa[3*j+1] -= sj * dx1; aa[3*j+2] -= sj * dx2;
        }
    }
}

static double energy(const std::vector<double> &xx, const std::vector<double> &vv) {
    double ke = 0.0, pe = 0.0;
    for (int i = 0; i < N; i++)
        ke += 0.5 * m[i] * (vv[3*i+0]*vv[3*i+0] + vv[3*i+1]*vv[3*i+1] + vv[3*i+2]*vv[3*i+2]);
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double dx0 = xx[3*j+0] - xx[3*i+0];
            double dx1 = xx[3*j+1] - xx[3*i+1];
            double dx2 = xx[3*j+2] - xx[3*i+2];
            double r = std::sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2 + eps2);
            pe -= m[i] * m[j] / r; // G = 1
        }
    }
    return ke + pe;
}

// Un paso KDK con dt; supone a = accel(x) ya calculado.
static void step(double dt) {
    for (int i = 0; i < 3 * N; i++) v[i] += a[i] * (dt * 0.5);
    for (int i = 0; i < 3 * N; i++) x[i] += v[i] * dt;
    accel(x, a);
    for (int i = 0; i < 3 * N; i++) v[i] += a[i] * (dt * 0.5);
}

int main(int argc, char **argv) {
    if (argc < 6) { std::fprintf(stderr, "uso: %s <ic_file> <eps> <dt> <steps> <reps>\n", argv[0]); return 2; }
    eps = std::atof(argv[2]); eps2 = eps * eps;
    double dt = std::atof(argv[3]);
    int steps = std::atoi(argv[4]);
    int reps = std::atoi(argv[5]);
    std::ifstream f(argv[1]);
    if (!f) { std::fprintf(stderr, "no puedo abrir %s\n", argv[1]); return 2; }
    std::string line;
    std::vector<double> mm, xx, vv;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        double mi, x1, x2, x3, v1, v2, v3;
        if (ss >> mi >> x1 >> x2 >> x3 >> v1 >> v2 >> v3) {
            mm.push_back(mi);
            xx.insert(xx.end(), {x1, x2, x3});
            vv.insert(vv.end(), {v1, v2, v3});
        }
    }
    N = (int)mm.size();
    m = mm; x = xx; v = vv;
    a.assign(3 * N, 0.0);
    x0 = x; v0 = v;
    double E0 = energy(x, v);
    std::vector<double> times(reps);
    double E1 = E0, closure = 0.0, checksum = 0.0;
    auto now_s = []() {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    // calentamiento: 10 pasos sin medir
    x = x0; v = v0;
    accel(x, a);
    for (int s = 0; s < 10; s++) step(dt);
    for (int r = 0; r < reps; r++) {
        x = x0; v = v0;
        accel(x, a);
        double t0 = now_s();
        for (int s = 0; s < steps; s++) step(dt);
        times[r] = now_s() - t0;
        E1 = energy(x, v);
    }
    if (N == 2) {
        for (int i = 0; i < 3 * N; i++) {
            double d = std::fabs(x[i] - x0[i]);
            if (d > closure) closure = d;
        }
    }
    for (int i = 0; i < 3 * N; i++) checksum += x[i];
    checksum += E1;
    double drift = std::fabs(E1 - E0) / std::fabs(E0);
    std::printf("{\"language\": \"C++\", \"N\": %d, \"steps\": %d, \"dt\": %.17g, \"eps\": %.17g, \"reps\": %d, \"times_s\": [",
           N, steps, dt, eps, reps);
    for (int r = 0; r < reps; r++) std::printf("%s%.17g", r ? ", " : "", times[r]);
    std::printf("], \"E_initial\": %.17g, \"E_final\": %.17g, \"rel_drift\": %.17g, ",
           E0, E1, drift);
    if (N == 2) std::printf("\"closure_err\": %.17g, ", closure);
    else std::printf("\"closure_err\": null, ");
    std::printf("\"checksum\": %.17g}\n", checksum);
    return 0;
}
