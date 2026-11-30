% Aceleración gravitacional directa O(N^2), G=1, suavizado de Plummer eps2.
% a_i = sum_j G m_j (x_j - x_i) / (|dx|^2 + eps2)^{3/2}. Vectorizado.
function a = nb_accel(x, m, eps2)
  n = size(x, 1);
  DX = zeros(n, n, 3);
  for c = 1:3
    DX(:, :, c) = x(:, c) - x(:, c)';
  endfor
  r2 = sum(DX.^2, 3) + eps2;
  r2(1:n+1:end) = Inf;  % sin auto-interacción (evita 0*Inf con eps=0)
  w = r2.^(-1.5) .* m';  % w(i,j) = inv_r3 * m_j
  a = zeros(n, 3);
  for c = 1:3
    a(:, c) = -sum(DX(:, :, c) .* w, 2);
  endfor
endfunction
