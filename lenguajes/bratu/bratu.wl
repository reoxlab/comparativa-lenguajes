(* Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
   FD + Newton, SparseArray + LinearSolve. Reference method, Fase 1.
   Usage: WolframKernel -script bratu.wl <lambda> <N> <reps>
   Prints one JSON object on stdout. *)

betaForLambda[lam_] := Which[
  lam == 1.0, 0.758582299525377,
  lam == 2.0, 1.178775526938701,
  lam == 3.5, 2.275926831419173,
  True, Missing[]
];

uExact[x_, beta_] := -2*Log[Cosh[beta*(x - 1/2)]/Cosh[beta/2]];

solveBratu[lam_, n_, tol_: 1*^-10, maxit_: 50] := Module[
  {h, h2, u, f, res, it, mat, du},
  h = 1/(n + 1); h2 = h^2;
  u = ConstantArray[0., n];
  res = Infinity; it = 0;
  While[it < maxit,
    f = (Join[{0.}, Most[u]] - 2*u + Join[Rest[u], {0.}])/h2 + lam*Exp[u];
    res = Max[Abs[f]];
    If[res < tol, Break[]];
    mat = SparseArray[{
      Band[{1, 1}] -> -2/h2 + lam*Exp[u],
      Band[{2, 1}] -> 1/h2,
      Band[{1, 2}] -> 1/h2}, {n, n}];
    du = LinearSolve[mat, -f];
    u = u + du;
    it++
  ];
  {u, it, res}
];

args = $ScriptCommandLine;
lam = ToExpression[args[[2]]];
n = ToExpression[args[[3]]];
reps = ToExpression[args[[4]]];
tol = 1*^-10; maxit = 50;
beta = betaForLambda[lam];
haveExact = ! MissingQ[beta];

{u, it, res} = solveBratu[lam, n, tol, maxit]; (* warmup, untimed *)
times = Table[
  First[AbsoluteTiming[{u, it, res} = solveBratu[lam, n, tol, maxit]]],
  {reps}];
h = 1/(n + 1);
x = Range[n]*h;
checksum = Total[u];
umax = Max[u];
out = <|
  "language" -> "Wolfram",
  "lambda" -> lam,
  "N" -> n,
  "tol" -> tol,
  "maxit" -> maxit,
  "reps" -> reps,
  "times_s" -> times,
  "iterations" -> it,
  "residual" -> res,
  "converged" -> res < tol,
  "umax" -> umax,
  "checksum" -> checksum|>;
If[haveExact,
  uex = uExact[#, beta] & /@ x;
  out["max_abs_err"] = Max[Abs[u - uex]];
  out["umax_exact"] = 2*Log[Cosh[beta/2]],
  out["max_abs_err"] = Null;
  out["umax_exact"] = Null];
Print[ExportString[out, "JSON"]];
