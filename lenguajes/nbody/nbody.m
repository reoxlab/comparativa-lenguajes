% N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
% Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
% Uso: octave --no-gui nbody.m <ic_file> <eps> <dt> <steps> <reps>
% Imprime un objeto JSON en stdout. Aceleración en nb_accel.m,
% energía en nb_energy.m.
args = argv();
ic_file = args{1}; eps = str2double(args{2}); dt = str2double(args{3});
steps = str2double(args{4}); reps = str2double(args{5});
eps2 = eps*eps;
fid = fopen(ic_file, "r");
data = textscan(fid, "%f %f %f %f %f %f %f", "CommentStyle", "#");
fclose(fid);
m = data{1}; x0 = [data{2} data{3} data{4}]; v0 = [data{5} data{6} data{7}];
n = length(m);
E0 = nb_energy(x0, v0, m, eps2);
% calentamiento: 10 pasos sin medir
x = x0; v = v0; a = nb_accel(x, m, eps2);
for s = 1:10
  v = v + a*(dt*0.5); x = x + v*dt; a = nb_accel(x, m, eps2); v = v + a*(dt*0.5);
endfor
times = zeros(1, reps);
E1 = E0;
for r = 1:reps
  x = x0; v = v0; a = nb_accel(x, m, eps2);
  tic();
  for s = 1:steps
    v = v + a*(dt*0.5); x = x + v*dt; a = nb_accel(x, m, eps2); v = v + a*(dt*0.5);
  endfor
  times(r) = toc();
  E1 = nb_energy(x, v, m, eps2);
endfor
if n == 2, closure = max(max(abs(x - x0))); else, closure = NaN; endif
checksum = sum(sum(x)) + E1;
drift = abs(E1 - E0) / abs(E0);
printf('{"language": "Octave", "N": %d, "steps": %d, "dt": %.17g, "eps": %.17g, "reps": %d, "times_s": [', n, steps, dt, eps, reps);
for r = 1:reps
  if r > 1, printf(', '); endif
  printf('%.17g', times(r));
endfor
printf('], "E_initial": %.17g, "E_final": %.17g, "rel_drift": %.17g, ', E0, E1, drift);
if n == 2
  printf('"closure_err": %.17g, ', closure);
else
  printf('"closure_err": null, ');
endif
printf('"checksum": %.17g}\n', checksum);
