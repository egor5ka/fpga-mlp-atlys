-- UART receiver, 8N1, parameterized by CLK_HZ and BAUD. Two-flop input synchronizer, mid-bit
-- sampling; valid is a 1-cycle pulse per received byte.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_rx is
  generic (
    CLK_HZ : integer := 100_000_000;
    BAUD   : integer := 115200
  );
  port (
    clk   : in  std_logic;
    rst   : in  std_logic;
    rx    : in  std_logic;
    data  : out std_logic_vector(7 downto 0);
    valid : out std_logic  -- 1-cycle pulse
  );
end uart_rx;

architecture rtl of uart_rx is
  constant CPB  : integer := CLK_HZ / BAUD;
  constant HALF : integer := CPB / 2;
  type state_t is (S_IDLE, S_START, S_DATA, S_STOP);
  signal st     : state_t := S_IDLE;
  signal sync1  : std_logic := '1';
  signal sync2  : std_logic := '1';
  signal cnt    : integer range 0 to CPB := 0;
  signal bitn   : integer range 0 to 7 := 0;
  signal shreg  : std_logic_vector(7 downto 0) := (others => '0');
  signal data_r : std_logic_vector(7 downto 0) := (others => '0');
  signal valid_r : std_logic := '0';
begin
  data  <= data_r;
  valid <= valid_r;

  process (clk)
  begin
    if rising_edge(clk) then
      sync1   <= rx;
      sync2   <= sync1;
      valid_r <= '0';
      if rst = '1' then
        st  <= S_IDLE;
        cnt <= 0;
      else
        case st is
          when S_IDLE =>
            cnt <= 0;
            if sync2 = '0' then
              st <= S_START;
            end if;
          when S_START =>
            if cnt = HALF - 1 then
              cnt <= 0;
              if sync2 = '0' then
                bitn <= 0;
                st   <= S_DATA;
              else
                st <= S_IDLE;
              end if;
            else
              cnt <= cnt + 1;
            end if;
          when S_DATA =>
            if cnt = CPB - 1 then
              cnt   <= 0;
              shreg <= sync2 & shreg(7 downto 1);
              if bitn = 7 then
                st <= S_STOP;
              else
                bitn <= bitn + 1;
              end if;
            else
              cnt <= cnt + 1;
            end if;
          when S_STOP =>
            if cnt = CPB - 1 then
              cnt <= 0;
              st  <= S_IDLE;
              if sync2 = '1' then
                data_r  <= shreg;
                valid_r <= '1';
              end if;
            else
              cnt <= cnt + 1;
            end if;
        end case;
      end if;
    end if;
  end process;
end rtl;
