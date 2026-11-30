% One Newton solve of Bratu 1D from u=0. Returns (u, updates, residual).
% FD + Newton, tridiagonal sparse solve. Reference method, Fase 1.
function [u, it, res] = solve_bratu(lam, n, tol, maxit)
  h = 1/(n+1); h2 = h*h;
  e = ones(n, 1);
  u = zeros(n, 1);
  res = 0; it = 0;
  for it = 0:maxit-1
    lap = ([0; u(1:end-1)] - 2*u + [u(2:end); 0]) / h2;
    F = lap + lam*exp(u);
    res = max(abs(F));
    if res < tol, break; endif
    A = spdiags([e/h2, -2*e/h2 + lam*exp(u), e/h2], [-1 0 1], n, n);
    u = u - A \ F;  % J du = -F  =>  du = -(A\F)
  endfor
endfunction
