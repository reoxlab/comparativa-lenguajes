! N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
! Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
! Uso: nbody <ic_file> <eps> <dt> <steps> <reps>
! Imprime un objeto JSON en stdout.
program nbody
  use iso_fortran_env, only: real64, int64
  implicit none
  integer, parameter :: dp = real64
  integer :: n, steps, reps, r, s
  real(dp) :: eps, eps2, dt, e0, e1, drift, closure, checksum
  real(dp), allocatable :: m(:), x(:,:), v(:,:), a(:,:), x0(:,:), v0(:,:)
  real(dp), allocatable :: times(:)
  integer(int64) :: c0, c1, rate
  character(len=256) :: ic_file, arg
  character(len=1024) :: line
  integer :: iu, ios, i

  if (command_argument_count() < 5) then
    write(0, *) 'uso: nbody <ic_file> <eps> <dt> <steps> <reps>'
    stop 2
  end if
  call get_command_argument(1, ic_file)
  call get_command_argument(2, arg); read(arg, *) eps
  call get_command_argument(3, arg); read(arg, *) dt
  call get_command_argument(4, arg); read(arg, *) steps
  call get_command_argument(5, arg); read(arg, *) reps
  eps2 = eps * eps

  ! contar cuerpos (dos pasadas: contar y leer)
  open(newunit=iu, file=trim(ic_file), status='old', action='read')
  n = 0
  do
    read(iu, '(A)', iostat=ios) line
    if (ios /= 0) exit
    if (len_trim(line) == 0) cycle
    if (line(1:1) == '#') cycle
    n = n + 1
  end do
  rewind(iu)
  allocate(m(n), x(3,n), v(3,n), a(3,n), x0(3,n), v0(3,n), times(reps))
  i = 0
  do
    read(iu, '(A)', iostat=ios) line
    if (ios /= 0) exit
    if (len_trim(line) == 0) cycle
    if (line(1:1) == '#') cycle
    i = i + 1
    read(line, *) m(i), x(1,i), x(2,i), x(3,i), v(1,i), v(2,i), v(3,i)
  end do
  close(iu)
  x0 = x; v0 = v
  e0 = energy(x, v)
  ! calentamiento: 10 pasos sin medir
  x = x0; v = v0
  call accel(x, a)
  do s = 1, 10
    call step(dt)
  end do
  do r = 1, reps
    x = x0; v = v0
    call accel(x, a)
    call system_clock(c0, rate)
    do s = 1, steps
      call step(dt)
    end do
    call system_clock(c1, rate)
    times(r) = real(c1 - c0, dp) / real(rate, dp)
    e1 = energy(x, v)
  end do
  closure = 0.0_dp
  if (n == 2) then
    do i = 1, 3 * n
      block
        real(dp) :: d
        d = abs(x(mod(i-1,3)+1, (i-1)/3+1) - x0(mod(i-1,3)+1, (i-1)/3+1))
        if (d > closure) closure = d
      end block
    end do
  end if
  checksum = sum(x) + e1
  drift = abs(e1 - e0) / abs(e0)
  write(*, '(A)', advance='no') '{"language": "Fortran", "N": '
  write(*, '(I0)', advance='no') n
  write(*, '(A, I0, A)', advance='no') ', "steps": ', steps, ', "dt": '
  write(*, '(ES24.16E3)', advance='no') dt
  write(*, '(A)', advance='no') ', "eps": '
  write(*, '(ES24.16E3)', advance='no') eps
  write(*, '(A, I0, A)', advance='no') ', "reps": ', reps, ', "times_s": ['
  do r = 1, reps
    if (r > 1) write(*, '(A)', advance='no') ', '
    write(*, '(ES24.16E3)', advance='no') times(r)
  end do
  write(*, '(A)', advance='no') '], "E_initial": '
  write(*, '(ES24.16E3)', advance='no') e0
  write(*, '(A)', advance='no') ', "E_final": '
  write(*, '(ES24.16E3)', advance='no') e1
  write(*, '(A)', advance='no') ', "rel_drift": '
  write(*, '(ES24.16E3)', advance='no') drift
  write(*, '(A)', advance='no') ', '
  if (n == 2) then
    write(*, '(A)', advance='no') '"closure_err": '
    write(*, '(ES24.16E3)', advance='no') closure
    write(*, '(A)', advance='no') ', '
  else
    write(*, '(A)', advance='no') '"closure_err": null, '
  end if
  write(*, '(A)', advance='no') '"checksum": '
  write(*, '(ES24.16E3)', advance='no') checksum
  write(*, '(A)') '}'

contains

  subroutine accel(xx, aa)
    real(dp), intent(in) :: xx(3,n)
    real(dp), intent(out) :: aa(3,n)
    integer :: i, j, c
    real(dp) :: dx(3), r2, inv_r, inv_r3, si, sj
    aa = 0.0_dp
    do i = 1, n
      do j = i + 1, n
        dx = xx(:,j) - xx(:,i)
        r2 = sum(dx * dx) + eps2
        inv_r = 1.0_dp / sqrt(r2)
        inv_r3 = inv_r * inv_r * inv_r
        si = m(j) * inv_r3  ! G = 1
        sj = m(i) * inv_r3
        do c = 1, 3
          aa(c,i) = aa(c,i) + si * dx(c)
          aa(c,j) = aa(c,j) - sj * dx(c)
        end do
      end do
    end do
  end subroutine accel

  function energy(xx, vv) result(e)
    real(dp), intent(in) :: xx(3,n), vv(3,n)
    real(dp) :: e, ke, pe, r
    integer :: i, j
    ke = 0.5_dp * sum(m * sum(vv * vv, dim=1))
    pe = 0.0_dp
    do i = 1, n
      do j = i + 1, n
        r = sqrt(sum((xx(:,j) - xx(:,i))**2) + eps2)
        pe = pe - m(i) * m(j) / r  ! G = 1
      end do
    end do
    e = ke + pe
  end function energy

  ! Un paso KDK con dt; supone a = accel(x) ya calculado.
  subroutine step(dt)
    real(dp), intent(in) :: dt
    v = v + a * (dt * 0.5_dp)
    x = x + v * dt
    call accel(x, a)
    v = v + a * (dt * 0.5_dp)
  end subroutine step

end program nbody
