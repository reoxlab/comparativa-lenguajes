(* N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
   Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
   Uso: WolframKernel -script nbody.wl <ic_file> <eps> <dt> <steps> <reps>
   Imprime un objeto JSON en stdout. *)

readIC[file_] := Module[{lines, data},
  lines = Select[Import[file, "Lines"], StringTake[#, 1] != "#" &];
  data = Map[ToExpression, StringSplit /@ lines, {2}];
  {data[[All, 1]], data[[All, 2 ;; 4]], data[[All, 5 ;; 7]]}
];

accel[x_, m_, eps2_] := Module[{dx1, dx2, dx3, r2, w},
  dx1 = Outer[Subtract, x[[All, 1]], x[[All, 1]]];
  dx2 = Outer[Subtract, x[[All, 2]], x[[All, 2]]];
  dx3 = Outer[Subtract, x[[All, 3]], x[[All, 3]]];
  r2 = dx1^2 + dx2^2 + dx3^2 + eps2;
  r2 = r2 + DiagonalMatrix[Table[Infinity, {Length[x]}]]; (* sin auto-interacción; evita 0*Inf con eps=0 *)
  w = (r2^(-3/2))*m; (* w[[i,j]] = inv_r3 * m_j *)
  Transpose[{-Total[dx1*w, {2}], -Total[dx2*w, {2}], -Total[dx3*w, {2}]}]
];

energy[x_, v_, m_, eps2_] := Module[{dx1, dx2, dx3, r2, r, s, ke, pe, n},
  n = Length[x];
  ke = 0.5*Total[m*Total[v^2, {2}]];
  dx1 = Outer[Subtract, x[[All, 1]], x[[All, 1]]];
  dx2 = Outer[Subtract, x[[All, 2]], x[[All, 2]]];
  dx3 = Outer[Subtract, x[[All, 3]], x[[All, 3]]];
  r2 = dx1^2 + dx2^2 + dx3^2 + eps2;
  r = Sqrt[r2];
  s = Outer[Times, m, m]/r;
  s = s - DiagonalMatrix[Diagonal[s]];
  pe = -0.5*Total[s, 2];
  ke + pe
];

kdkStep[x_, v_, a_, m_, eps2_, dt_] := Module[{v2, x2, a2},
  v2 = v + a*(dt*0.5);
  x2 = x + v2*dt;
  a2 = accel[x2, m, eps2];
  {x2, v2 + a2*(dt*0.5), a2}
];

args = $ScriptCommandLine;
icFile = args[[2]];
eps = ToExpression[args[[3]]];
dt = ToExpression[args[[4]]];
steps = ToExpression[args[[5]]];
reps = ToExpression[args[[6]]];
eps2 = eps^2;
{m, x0, v0} = readIC[icFile];
n = Length[m];
e0 = energy[x0, v0, m, eps2];
(* calentamiento: 10 pasos sin medir *)
{x, v, a} = {x0, v0, accel[x0, m, eps2]};
Do[{x, v, a} = kdkStep[x, v, a, m, eps2, dt], {10}];
times = Table[
  {x, v, a} = {x0, v0, accel[x0, m, eps2]};
  First[AbsoluteTiming[
    Do[{x, v, a} = kdkStep[x, v, a, m, eps2, dt], {steps}]]],
  {reps}];
e1 = energy[x, v, m, eps2];
closure = If[n == 2, Max[Abs[x - x0]], Null];
out = <|
  "language" -> "Wolfram",
  "N" -> n,
  "steps" -> steps,
  "dt" -> dt,
  "eps" -> eps,
  "reps" -> reps,
  "times_s" -> times,
  "E_initial" -> e0,
  "E_final" -> e1,
  "rel_drift" -> Abs[e1 - e0]/Abs[e0],
  "closure_err" -> closure,
  "checksum" -> Total[x, 2] + e1|>;
Print[ExportString[out, "JSON"]];
