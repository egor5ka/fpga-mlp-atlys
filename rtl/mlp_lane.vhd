-- One hidden-neuron lane of the 64-16-10 MLP (docs/hw_spec.md).
-- Holds column j of W1 (addr 0..63), B1 (64) and row j of W2 (65..74) in one weight RAM (75 of
-- 128 words used), plus h, d1 and e, and a single 18x18 multiplier (one DSP48A1).
-- The core issues one micro-op per cycle (stage t). Work listed at a stage happens during that
-- cycle and is registered at its end, so the result is visible one stage later:
--   t   : raddr, mode, first presented; RAM read starts
--   t+1 : RAM dout, x_data and bc valid; operands registered
--   t+2 : product registered
--   t+3 : accumulate / capture (acc, hd, delta)
--   t+4 : new weight = sat(old - delta)
--   t+5 : RAM write
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.mlp_pkg.all;

entity mlp_lane is
  generic (LR_SHIFT : natural range 4 to 8 := 4);
  port (
    clk       : in  std_logic;
    rst       : in  std_logic;
    -- INIT write port
    init_we   : in  std_logic;
    init_addr : in  unsigned(6 downto 0);
    init_data : in  std_logic_vector(23 downto 0);
    -- micro-op issue (stage t)
    raddr     : in  unsigned(6 downto 0);
    mode      : in  std_logic_vector(3 downto 0);
    first     : in  std_logic;
    -- operands valid at stage t+1
    x_data    : in  std_logic_vector(4 downto 0);
    bc        : in  signed(13 downto 0);          -- d2[k]
    -- hidden activation load
    h_ld      : in  std_logic;
    h_in      : in  unsigned(12 downto 0);
    -- outputs
    rd_data   : out std_logic_vector(23 downto 0);  -- RAM read data, 1 clock after raddr
    z_addr    : out unsigned(9 downto 0);           -- LUT address of acc1 (free running)
    prod      : out signed(35 downto 0)             -- product register, visible in stage t+3
  );
end entity mlp_lane;

architecture rtl of mlp_lane is
  type ram_t is array (0 to 127) of std_logic_vector(23 downto 0);
  signal ram    : ram_t := (others => (others => '0'));
  signal dout   : std_logic_vector(23 downto 0) := (others => '0');
  signal wr_en  : std_logic;
  signal wr_addr: unsigned(6 downto 0);
  signal wr_data: std_logic_vector(23 downto 0);

  signal mode_1, mode_2, mode_3, mode_4 : std_logic_vector(3 downto 0) := M_NOP;
  signal first_1, first_2, first_3 : std_logic := '0';
  signal addr_1, addr_2, addr_3, addr_4 : unsigned(6 downto 0) := (others => '0');
  signal upd_we_r   : std_logic := '0';
  signal upd_addr_r : unsigned(6 downto 0) := (others => '0');
  signal upd_data_r : std_logic_vector(23 downto 0) := (others => '0');

  signal opa, opb : signed(17 downto 0) := (others => '0');
  signal prod_r   : signed(35 downto 0) := (others => '0');
  signal acc      : signed(39 downto 0) := (others => '0');
  signal wo2, wo3, wo4 : std_logic_vector(23 downto 0) := (others => '0');
  signal delta_r  : signed(27 downto 0) := (others => '0');
  signal h_r      : unsigned(12 downto 0) := (others => '0');
  signal hd_r, d1_r, e_r : signed(17 downto 0) := (others => '0');
  signal bias_r   : std_logic_vector(23 downto 0) := (others => '0');
  signal e_s      : signed(26 downto 0) := (others => '0');
  signal z_r      : signed(39 downto 0) := (others => '0');
  signal z_addr_r : unsigned(9 downto 0) := (others => '0');

  signal h_s : signed(17 downto 0);
begin
  rd_data <= dout;
  z_addr  <= z_addr_r;
  prod    <= prod_r;
  h_s     <= signed(resize(h_r, 18));

  wr_en   <= init_we or upd_we_r;
  wr_addr <= init_addr when init_we = '1' else upd_addr_r;
  wr_data <= init_data when init_we = '1' else upd_data_r;

  -- weight RAM (75 of 128 words used): one write port, one synchronous read port
  process (clk)
  begin
    if rising_edge(clk) then
      if wr_en = '1' then
        ram(to_integer(wr_addr)) <= wr_data;
      end if;
      dout <= ram(to_integer(raddr));
    end if;
  end process;

  -- control / address pipeline
  process (clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        mode_1 <= M_NOP; mode_2 <= M_NOP; mode_3 <= M_NOP; mode_4 <= M_NOP;
        upd_we_r <= '0';
      else
        mode_1 <= mode;   mode_2 <= mode_1; mode_3 <= mode_2; mode_4 <= mode_3;
        if mode_4 = M_W2U or mode_4 = M_W1U or mode_4 = M_B1U then
          upd_we_r <= '1';
        else
          upd_we_r <= '0';
        end if;
      end if;
      first_1 <= first; first_2 <= first_1; first_3 <= first_2;
      addr_1 <= raddr;  addr_2 <= addr_1; addr_3 <= addr_2; addr_4 <= addr_3;
      upd_addr_r <= addr_4;
    end if;
  end process;

  -- operand select (stage t+1)
  process (clk)
  begin
    if rising_edge(clk) then
      if mode_1 = M_L1 then
        opa <= signed(resize(unsigned(x_data), 18));
        opb <= signed(dout(23 downto 6));
      elsif mode_1 = M_L2 then
        opa <= h_s;
        opb <= signed(dout(23 downto 6));
      elsif mode_1 = M_E then
        opa <= signed(dout(23 downto 6));
        opb <= resize(bc, 18);
      elsif mode_1 = M_HD then
        opa <= h_s;
        opb <= to_signed(4096, 18) - h_s;
      elsif mode_1 = M_D1 then
        opa <= e_r;
        opb <= hd_r;
      elsif mode_1 = M_W2U then
        opa <= h_s;
        opb <= resize(bc, 18);
      elsif mode_1 = M_W1U then
        opa <= signed(resize(unsigned(x_data), 18));
        opb <= d1_r;
      elsif mode_1 = M_B1U then
        opa <= d1_r;
        opb <= to_signed(1, 18);
      else
        opa <= (others => '0');
        opb <= (others => '0');
      end if;
      if mode_1 = M_B1R then
        bias_r <= dout;
      end if;
      wo2 <= dout; wo3 <= wo2; wo4 <= wo3;
    end if;
  end process;

  -- multiplier (maps to a DSP48A1: A/B regs, M reg)
  process (clk)
  begin
    if rising_edge(clk) then
      prod_r <= opa * opb;
    end if;
  end process;

  -- accumulate / capture (stage t+3) and weight update (stage t+4)
  process (clk)
  begin
    if rising_edge(clk) then
      if mode_3 = M_L1 or mode_3 = M_E then
        if first_3 = '1' then
          acc <= resize(prod_r, 40);
        else
          acc <= acc + resize(prod_r, 40);
        end if;
      elsif mode_3 = M_HD then
        hd_r <= signed(resize(unsigned(prod_r(22 downto 12)), 18));
      elsif mode_3 = M_D1 then
        delta_r <= rshr(prod_r, 12, 28);
      elsif mode_3 = M_W2U then
        delta_r <= rshr(prod_r, 4 + LR_SHIFT, 28);
      elsif mode_3 = M_W1U then
        delta_r <= rshr(prod_r, LR_SHIFT - 4, 28);
      elsif mode_3 = M_B1U then
        delta_r <= rshr(prod_r, LR_SHIFT - 8, 28);
      end if;

      if mode_4 = M_D1 then
        d1_r <= sat(delta_r, 18);
      end if;
      upd_data_r <= std_logic_vector(sat(resize(signed(wo4), 28) - delta_r, 24));
    end if;
  end process;

  -- h register
  process (clk)
  begin
    if rising_edge(clk) then
      if h_ld = '1' then
        h_r <= h_in;
      end if;
    end if;
  end process;

  -- free running post-processing of acc: e (after E phase) and sigmoid address (after L1)
  process (clk)
  begin
    if rising_edge(clk) then
      e_s      <= rshr(acc, 14, 27);
      e_r      <= sat(e_s, 18);
      z_r      <= acc + resize(signed(bias_r(23 downto 2)), 40);
      z_addr_r <= lut_addr(z_r(39 downto 12));
    end if;
  end process;
end architecture rtl;
