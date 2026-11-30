% Energía total (cinética + potencial con el mismo suavizado eps2), G=1.
function E = nb_energy(x, v, m, eps2)
  n = size(x, 1);
  ke = 0.5 * sum(m .* sum(v.^2, 2));
  DX = zeros(n, n, 3);
  for c = 1:3
    DX(:, :, c) = x(:, c) - x(:, c)';
  endfor
  r = sqrt(sum(DX.^2, 3) + eps2);
  S = (m * m') ./ r;
  S(1:n+1:end) = 0;  % sin auto-interacción
  pe = -0.5 * sum(S(:));
  E = ke + pe;
endfunction
