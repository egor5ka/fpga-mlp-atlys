-- Shared helpers for the MLP core: lane micro-op codes, rounding shift, saturation and LUT address.
-- Pure functions and constants, no timing of their own.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

package mlp_pkg is
  -- lane micro-ops (issued by mlp_core, one per cycle per lane)
  constant M_NOP : std_logic_vector(3 downto 0) := "0000";
  constant M_B1R : std_logic_vector(3 downto 0) := "0001";  -- latch B1 (bias) from RAM
  constant M_L1  : std_logic_vector(3 downto 0) := "0010";  -- acc += px * (W1 >> 6)
  constant M_L2  : std_logic_vector(3 downto 0) := "0011";  -- prod = h * (W2 >> 6), to adder tree
  constant M_E   : std_logic_vector(3 downto 0) := "0100";  -- acc += (W2 >> 6) * d2[k]
  constant M_HD  : std_logic_vector(3 downto 0) := "0101";  -- hd = h*(4096-h) >> 12
  constant M_D1  : std_logic_vector(3 downto 0) := "0110";  -- d1 = sat(rshr(e*hd, 12))
  constant M_W2U : std_logic_vector(3 downto 0) := "0111";  -- W2 update
  constant M_W1U : std_logic_vector(3 downto 0) := "1000";  -- W1 update
  constant M_B1U : std_logic_vector(3 downto 0) := "1001";  -- B1 update

  -- right shift by n rounding half up (n <= 0: left shift by -n); result resized to w bits
  function rshr(v : signed; n : integer; w : positive) return signed;
  -- clamp to the signed w-bit range
  function sat(v : signed; w : positive) return signed;
  -- sigmoid LUT address from z*64: clamp(v, -512, 511) + 512
  function lut_addr(v : signed) return unsigned;
end package mlp_pkg;

package body mlp_pkg is

  function rshr(v : signed; n : integer; w : positive) return signed is
    constant L : positive := v'length + 16;
    variable t : signed(L-1 downto 0);
    variable k : integer;
  begin
    t := resize(v, L);
    if n <= 0 then
      k := -n;
      t := shift_left(t, k);
    else
      k := n;
      t := shift_right(t + shift_left(to_signed(1, L), k - 1), k);
    end if;
    return resize(t, w);
  end function;

  function sat(v : signed; w : positive) return signed is
    constant L  : positive := v'length;
    variable x  : signed(L-1 downto 0);
    variable r  : signed(w-1 downto 0);
  begin
    x := v;
    if L <= w then
      r := resize(x, w);
    elsif x > to_signed(2**(w-1) - 1, L) then
      r := to_signed(2**(w-1) - 1, w);
    elsif x < to_signed(-(2**(w-1)), L) then
      r := to_signed(-(2**(w-1)), w);
    else
      r := x(w-1 downto 0);
    end if;
    return r;
  end function;

  function lut_addr(v : signed) return unsigned is
    constant L : positive := v'length;
    variable x : signed(L-1 downto 0);
    variable r : unsigned(9 downto 0);
  begin
    x := v;
    if x < to_signed(-512, L) then
      r := (others => '0');
    elsif x > to_signed(511, L) then
      r := (others => '1');
    else
      r := unsigned(x(9 downto 0));
      r(9) := not r(9);           -- + 512 modulo 1024
    end if;
    return r;
  end function;

end package body mlp_pkg;
