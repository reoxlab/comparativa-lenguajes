% Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
% FD + Newton, sparse tridiagonal + backslash. Reference method, Fase 1.
% Usage: octave --no-gui bratu.m <lambda> <N> <reps>
% Prints one JSON object on stdout. Solver in solve_bratu.m.
args = argv();
lam = str2double(args{1}); n = str2double(args{2}); reps = str2double(args{3});
tol = 1e-10; maxit = 50;
beta_map = containers.Map({1.0, 2.0, 3.5}, {0.758582299525377, 1.178775526938701, 2.275926831419173});
have_exact = isKey(beta_map, lam);
if have_exact, beta = beta_map(lam); else, beta = NaN; endif
[u, it, res] = solve_bratu(lam, n, tol, maxit);  % warmup, untimed
times = zeros(1, reps);
for r = 1:reps
  tic();
  [u, it, res] = solve_bratu(lam, n, tol, maxit);
  times(r) = toc();
endfor
h = 1/(n+1);
x = (1:n)' * h;
checksum = sum(u);
umax = max(u);
if have_exact
  uex = -2*log(cosh(beta*(x-0.5))/cosh(beta*0.5));
  maxerr = max(abs(u - uex));
  umax_exact = 2*log(cosh(beta*0.5));
else
  maxerr = NaN; umax_exact = NaN;
endif
% JSON output (manual: full precision, no dependency on jsonencode)
printf('{"language": "Octave", "lambda": %.17g, "N": %d, "tol": 1e-10, "maxit": 50, "reps": %d, "times_s": [', lam, n, reps);
for r = 1:reps
  if r > 1, printf(', '); endif
  printf('%.17g', times(r));
endfor
if res < tol, conv = "true"; else, conv = "false"; endif
printf('], "iterations": %d, "residual": %.17g, "converged": %s, ', it, res, conv);
if have_exact
  printf('"max_abs_err": %.17g, "umax": %.17g, "umax_exact": %.17g, ', maxerr, umax, umax_exact);
else
  printf('"max_abs_err": null, "umax": %.17g, "umax_exact": null, ', umax);
endif
printf('"checksum": %.17g}\n', checksum);
