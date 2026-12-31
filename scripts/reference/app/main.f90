program main
!! Generate reference data for the tests of pbelib. The results are written in JSON to the standard
!! output. Run from this directory:
!!
!!   fpm run --profile release > ../../crates/pbelib/tests/data/pbepack.json
!!
!! The errors of pbepack listed in `specs/design.md` are present in the data.
   use, intrinsic :: iso_fortran_env, only: dp => real64, stdout => output_unit
   use pbepack, only: pbe
   use hrweno_grids, only: grid1
   use hrweno_weno, only: weno
   implicit none

   integer, parameter :: nc = 30
   real(dp) :: y(1:0)
   type(grid1) :: grids(4)
   character(11), parameter :: names(4) = [character(11) :: "linear", "bilinear", "logarithmic", "geometric"]
   integer :: moment
   integer :: i, k
   logical :: first

   call grids(1)%linear(0.0_dp, 10.0_dp, nc)
   call grids(2)%bilinear(0.0_dp, 2.0_dp, 10.0_dp, [12, nc - 12])
   call grids(3)%log(1e-2_dp, 1e1_dp, nc)
   call grids(4)%geometric(0.0_dp, 10.0_dp, 1.1_dp, nc)

   write (stdout, '(a)') "{"

   write (stdout, '(a)') '"grids": {'
   do i = 1, 4
      write (stdout, '(a)') '"'//trim(names(i))//'": {'
      call put("edges", grids(i)%edges, .false.)
      call put("center", grids(i)%center, .false.)
      call put("width", grids(i)%width, .true.)
      write (stdout, '(a)') trim(merge("},", "} ", i < 4))
   end do
   write (stdout, '(a)') "},"

   write (stdout, '(a)') '"weno": ['
   first = .true.
   do i = 1, 4
      do k = 1, 3
         call put_weno(i, k)
      end do
   end do
   write (stdout, '(a)') "],"

   write (stdout, '(a)') '"aggregation": ['
   first = .true.
   do i = 1, 4
      do moment = 1, 3, 2
         call put_aggregation(i, "constant")
         call put_aggregation(i, "sum")
      end do
   end do
   write (stdout, '(a)') "],"

   write (stdout, '(a)') '"breakage": ['
   first = .true.
   do i = 1, 4
      do moment = 1, 3, 2
         call put_breakage(i)
      end do
   end do
   write (stdout, '(a)') "],"

   write (stdout, '(a)') '"growth": ['
   first = .true.
   do i = 1, 4
      call put_growth(i, "constant")
      call put_growth(i, "linear")
   end do
   write (stdout, '(a)') "]"

   write (stdout, '(a)') "}"

contains

   subroutine open_case(igrid)
      integer, intent(in) :: igrid
      if (.not. first) write (stdout, '(a)') ","
      first = .false.
      write (stdout, '(a)') '{"grid": "'//trim(names(igrid))//'",'
   end subroutine

   subroutine put_integer(name, value)
      character(*), intent(in) :: name
      integer, intent(in) :: value
      write (stdout, '(a,i0,a)') '"'//name//'": ', value, ","
   end subroutine

   subroutine put(name, x, last)
      character(*), intent(in) :: name
      real(dp), intent(in) :: x(:)
      logical, intent(in) :: last
      integer :: j
      write (stdout, '(a)', advance="no") '"'//name//'": ['
      do j = 1, size(x)
         write (stdout, '(es24.16e3)', advance="no") x(j)
         if (j < size(x)) write (stdout, '(a)', advance="no") ","
      end do
      write (stdout, '(a)') "]"//trim(merge(" ", ",", last))
   end subroutine

   function wave(gx) result(u)
      !! Smooth distribution with a discontinuity.
      type(grid1), intent(in) :: gx
      real(dp) :: u(gx%ncells)
      u = gx%center*exp(-gx%center)
      where (gx%center > 3.0_dp .and. gx%center < 5.0_dp) u = u + 1.0_dp
   end function

   subroutine put_weno(igrid, order)
      integer, intent(in) :: igrid, order
      type(weno) :: w
      real(dp), dimension(nc) :: u, ul, ur
      w = weno(nc, k=order, eps=1e-6_dp, xedges=grids(igrid)%edges)
      if (.not. w%status%ok()) error stop "weno"
      u = wave(grids(igrid))
      call w%reconstruct(u, ul, ur)
      call open_case(igrid)
      call put_integer("k", order)
      call put("u", u, .false.)
      call put("left", ul, .false.)
      call put("right", ur, .true.)
      write (stdout, '(a)') "}"
   end subroutine

   subroutine put_aggregation(igrid, kernel)
      integer, intent(in) :: igrid
      character(*), intent(in) :: kernel
      type(pbe) :: eq
      real(dp), dimension(nc) :: u, birth, death
      if (kernel == "sum") then
         eq = pbe(grids(igrid), a=asum, moment=moment, name="ref")
      else
         eq = pbe(grids(igrid), a=aconstant, moment=moment, name="ref")
      end if
      u = wave(grids(igrid))
      call eq%agg%eval(u, y, udot_birth=birth, udot_death=death)
      call open_case(igrid)
      write (stdout, '(a)') '"kernel": "'//kernel//'",'
      call put_integer("moment", moment)
      call put("u", u, .false.)
      call put("birth", birth, .false.)
      call put("death", death, .true.)
      write (stdout, '(a)') "}"
   end subroutine

   subroutine put_breakage(igrid)
      !! Rate b(x) = x and uniform fragments (in terms of x**moment).
      integer, intent(in) :: igrid
      type(pbe) :: eq
      real(dp), dimension(nc) :: u, birth, death
      eq = pbe(grids(igrid), b=blinear, d=duniform, moment=moment, name="ref")
      u = wave(grids(igrid))
      call eq%break%eval(u, y, udot_birth=birth, udot_death=death)
      call open_case(igrid)
      call put_integer("moment", moment)
      call put("u", u, .false.)
      call put("birth", birth, .false.)
      call put("death", death, .true.)
      write (stdout, '(a)') "}"
   end subroutine

   subroutine put_growth(igrid, rate)
      integer, intent(in) :: igrid
      character(*), intent(in) :: rate
      type(pbe) :: eq
      real(dp), dimension(nc) :: u, udot
      if (rate == "linear") then
         eq = pbe(grids(igrid), g=glinear, name="ref")
      else
         eq = pbe(grids(igrid), g=gconstant, name="ref")
      end if
      u = wave(grids(igrid))
      call eq%growth%eval(u, y, udot=udot)
      call open_case(igrid)
      write (stdout, '(a)') '"rate": "'//rate//'",'
      call put("u", u, .false.)
      call put("udot", udot, .true.)
      write (stdout, '(a)') "}"
   end subroutine

   pure real(dp) function aconstant(xa, xb, y) result(res)
      real(dp), intent(in) :: xa, xb, y(:)
      res = 1.0_dp
   end function

   pure real(dp) function asum(xa, xb, y) result(res)
      real(dp), intent(in) :: xa, xb, y(:)
      res = xa + xb
   end function

   pure real(dp) function blinear(x, y) result(res)
      real(dp), intent(in) :: x, y(:)
      res = x
   end function

   pure real(dp) function duniform(xd, xo, y) result(res)
      real(dp), intent(in) :: xd, xo, y(:)
      res = 2*moment*xd**(moment - 1)/xo**moment
   end function

   pure real(dp) function gconstant(x, y) result(res)
      real(dp), intent(in) :: x, y(:)
      res = 1.0_dp
   end function

   pure real(dp) function glinear(x, y) result(res)
      real(dp), intent(in) :: x, y(:)
      res = x
   end function

end program main
