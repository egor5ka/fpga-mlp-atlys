-- Sample storage: 2048 x 64 x 5-bit pixel RAM (17-bit address = idx & pixel) and a 2048 x 4-bit
-- label RAM. Simple dual port, synchronous read (1-clock latency), inferred as block RAM.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity sample_ram is
  port (
    clk       : in  std_logic;
    -- pixel RAM
    we        : in  std_logic;
    waddr     : in  std_logic_vector(16 downto 0);
    wdata     : in  std_logic_vector(4 downto 0);
    raddr     : in  std_logic_vector(16 downto 0);
    rdata     : out std_logic_vector(4 downto 0);
    -- label RAM
    lbl_we    : in  std_logic;
    lbl_waddr : in  std_logic_vector(10 downto 0);
    lbl_wdata : in  std_logic_vector(3 downto 0);
    lbl_raddr : in  std_logic_vector(10 downto 0);
    lbl_rdata : out std_logic_vector(3 downto 0)
  );
end sample_ram;

architecture rtl of sample_ram is
  type pix_t is array (0 to 131071) of std_logic_vector(4 downto 0);
  type lbl_t is array (0 to 2047) of std_logic_vector(3 downto 0);
  signal pix_ram : pix_t := (others => (others => '0'));
  signal lbl_ram : lbl_t := (others => (others => '0'));
  attribute ram_style : string;
  attribute ram_style of pix_ram : signal is "block";
  attribute ram_style of lbl_ram : signal is "block";
begin
  process (clk)
  begin
    if rising_edge(clk) then
      if we = '1' then
        pix_ram(to_integer(unsigned(waddr))) <= wdata;
      end if;
      rdata <= pix_ram(to_integer(unsigned(raddr)));
    end if;
  end process;

  process (clk)
  begin
    if rising_edge(clk) then
      if lbl_we = '1' then
        lbl_ram(to_integer(unsigned(lbl_waddr))) <= lbl_wdata;
      end if;
      lbl_rdata <= lbl_ram(to_integer(unsigned(lbl_raddr)));
    end if;
  end process;
end rtl;
