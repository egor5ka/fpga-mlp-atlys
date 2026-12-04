-- UART transmitter, 8N1, parameterized by CLK_HZ and BAUD. busy goes high the clock after start
-- and falls at the end of the stop bit.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_tx is
  generic (
    CLK_HZ : integer := 100_000_000;
    BAUD   : integer := 115200
  );
  port (
    clk   : in  std_logic;
    rst   : in  std_logic;
    start : in  std_logic;  -- 1-cycle pulse, sampled when busy = '0'
    data  : in  std_logic_vector(7 downto 0);
    tx    : out std_logic;
    busy  : out std_logic
  );
end uart_tx;

architecture rtl of uart_tx is
  constant CPB : integer := CLK_HZ / BAUD;
  signal tx_r   : std_logic := '1';
  signal busy_r : std_logic := '0';
  signal shreg  : std_logic_vector(8 downto 0) := (others => '1');
  signal cnt    : integer range 0 to CPB := 0;
  signal bitn   : integer range 0 to 9 := 0;
begin
  tx   <= tx_r;
  busy <= busy_r;

  process (clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        tx_r   <= '1';
        busy_r <= '0';
        cnt    <= 0;
        bitn   <= 0;
      elsif busy_r = '0' then
        if start = '1' then
          tx_r   <= '0';                 -- start bit
          shreg  <= '1' & data;          -- d0..d7, stop
          busy_r <= '1';
          cnt    <= 0;
          bitn   <= 0;
        end if;
      else
        if cnt = CPB - 1 then
          cnt <= 0;
          if bitn < 9 then
            tx_r  <= shreg(0);
            shreg <= '1' & shreg(8 downto 1);
            bitn  <= bitn + 1;
          else
            busy_r <= '0';
          end if;
        else
          cnt <= cnt + 1;
        end if;
      end if;
    end if;
  end process;
end rtl;
