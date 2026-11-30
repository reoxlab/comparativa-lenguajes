! Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
! FD + Newton, tridiagonal (Thomas) solve. Reference method, Fase 1.
! Usage: bratu <lambda> <N> <reps>
! Prints one JSON object on stdout.
program bratu
  use iso_fortran_env, only: real64, int64
  use ieee_arithmetic, only: ieee_is_nan, ieee_is_finite, ieee_value, ieee_quiet_nan, ieee_positive_inf
  implicit none
  integer, parameter :: dp = real64
  real(dp), parameter :: tol = 1.0e-10_dp
  integer, parameter :: maxit = 50
  real(dp) :: lam, beta, res, checksum, umax, maxerr
  integer :: n, reps, it, r
  logical :: converged, have_exact
  real(dp), allocatable :: u(:), times(:)
  integer(int64) :: c0, c1, rate
  character(len=32) :: arg

  if (command_argument_count() < 3) then
    write(0, *) 'usage: bratu <lambda> <N> <reps>'
    stop 2
  end if
  call get_command_argument(1, arg); read(arg, *) lam
  call get_command_argument(2, arg); read(arg, *) n
  call get_command_argument(3, arg); read(arg, *) reps
  beta = beta_for_lambda(lam)
  have_exact = .not. ieee_is_nan(beta)
  allocate(u(n), times(reps))

  call solve_bratu(lam, n, tol, maxit, u, it, res)  ! warmup, untimed
  do r = 1, reps
    call system_clock(c0, rate)
    call solve_bratu(lam, n, tol, maxit, u, it, res)
    call system_clock(c1, rate)
    times(r) = real(c1 - c0, dp) / real(rate, dp)
  end do
  converged = res < tol
  checksum = 0.0_dp; umax = 0.0_dp; maxerr = 0.0_dp
  block
    real(dp) :: h, e
    integer :: i
    logical :: any_nan
    h = 1.0_dp / (n + 1)
    any_nan = .false.
    do i = 1, n
      if (ieee_is_nan(u(i))) any_nan = .true.
      checksum = checksum + u(i)
      if (u(i) > umax) umax = u(i)
      if (have_exact) then
        e = abs(u(i) - u_exact(i * h, beta))
        if (e > maxerr) maxerr = e
      end if
    end do
    if (any_nan) then
      umax = ieee_value(umax, ieee_quiet_nan)
      checksum = ieee_value(checksum, ieee_quiet_nan)
      maxerr = ieee_value(maxerr, ieee_quiet_nan)
    end if
  end block
  write(*, '(A)', advance='no') '{"language": "Fortran", "lambda": '
  write(*, '(ES24.16E3)', advance='no') lam
  write(*, '(A, I0, A, I0, A)', advance='no') ', "N": ', n, ', "tol": 1e-10, "maxit": 50, "reps": ', reps, ', "times_s": ['
  do r = 1, reps
    if (r > 1) write(*, '(A)', advance='no') ', '
    write(*, '(ES24.16E3)', advance='no') times(r)
  end do
  write(*, '(A, I0, A)', advance='no') '], "iterations": ', it, ', "residual": '
  call wnum(res)
  if (converged) then
    write(*, '(A)', advance='no') ', "converged": true, '
  else
    write(*, '(A)', advance='no') ', "converged": false, '
  end if
  if (have_exact) then
    write(*, '(A)', advance='no') '"max_abs_err": '
    call wnum(maxerr)
    write(*, '(A)', advance='no') ', "umax": '
    call wnum(umax)
    write(*, '(A)', advance='no') ', "umax_exact": '
    write(*, '(ES24.16E3)', advance='no') 2.0_dp * log(cosh(beta * 0.5_dp))
    write(*, '(A)', advance='no') ', '
  else
    write(*, '(A)', advance='no') '"max_abs_err": null, "umax": '
    call wnum(umax)
    write(*, '(A)', advance='no') ', "umax_exact": null, '
  end if
  write(*, '(A)', advance='no') '"checksum": '
  call wnum(checksum)
  write(*, '(A)') '}'

contains

  ! JSON number: finite -> ES, otherwise null (NaN/inf are not valid JSON).
  subroutine wnum(v)
    real(dp), intent(in) :: v
    if (ieee_is_finite(v)) then
      write(*, '(ES24.16E3)', advance='no') v
    else
      write(*, '(A)', advance='no') 'null'
    end if
  end subroutine wnum

  pure function beta_for_lambda(lam) result(beta)
    use ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    real(dp), intent(in) :: lam
    real(dp) :: beta
    if (lam == 1.0_dp) then
      beta = 0.758582299525377_dp
    else if (lam == 2.0_dp) then
      beta = 1.178775526938701_dp
    else if (lam == 3.5_dp) then
      beta = 2.275926831419173_dp
    else
      beta = ieee_value(beta, ieee_quiet_nan)  ! no closed-form beta (lam >= lam_c)
    end if
  end function beta_for_lambda

  pure function u_exact(x, beta) result(u)
    real(dp), intent(in) :: x, beta
    real(dp) :: u
    u = -2.0_dp * log(cosh(beta * (x - 0.5_dp)) / cosh(beta * 0.5_dp))
  end function u_exact

  ! One Newton solve from u=0. Returns updates applied; residual in res.
  subroutine solve_bratu(lam, n, tol, maxit, u, it, res)
    real(dp), intent(in) :: lam, tol
    integer, intent(in) :: n, maxit
    real(dp), intent(out) :: u(n), res
    integer, intent(out) :: it
    real(dp) :: h, h2, b0, bi, m
    real(dp), allocatable :: f(:), cp(:), dpv(:)
    integer :: i
    h = 1.0_dp / (n + 1)
    h2 = h * h
    allocate(f(n), cp(n), dpv(n))
    u = 0.0_dp
    res = 0.0_dp
    do it = 0, maxit - 1
      res = 0.0_dp
      do i = 1, n
        block
          real(dp) :: um, up, fv
          um = 0.0_dp; if (i > 1) um = u(i-1)
          up = 0.0_dp; if (i < n) up = u(i+1)
          fv = (um - 2.0_dp * u(i) + up) / h2 + lam * exp(u(i))
          f(i) = fv
          ! NaN: las comparaciones con NaN son falsas y el max lo
          ! ignoraria (res quedaria 0 -> falso "convergido").
          if (ieee_is_nan(fv)) then
            res = ieee_value(res, ieee_positive_inf)
          else if (abs(fv) > res) then
            res = abs(fv)
          end if
        end block
      end do
      if (res < tol) exit
      ! Thomas: J du = -F, J = tridiag(1/h2, -2/h2 + lam*exp(u_i), 1/h2)
      b0 = -2.0_dp / h2 + lam * exp(u(1))
      cp(1) = (1.0_dp / h2) / b0
      dpv(1) = -f(1) / b0
      do i = 2, n
        bi = -2.0_dp / h2 + lam * exp(u(i))
        m = bi - (1.0_dp / h2) * cp(i-1)
        if (i < n) cp(i) = (1.0_dp / h2) / m
        dpv(i) = (-f(i) - (1.0_dp / h2) * dpv(i-1)) / m
      end do
      do i = n - 1, 1, -1
        dpv(i) = dpv(i) - cp(i) * dpv(i+1)
      end do
      u = u + dpv
    end do
    deallocate(f, cp, dpv)
  end subroutine solve_bratu

end program bratu
