-- Atlys top level: UART command FSM (INIT / LOAD / TRAIN / INFER, docs/hw_spec.md) around mlp_core.
--
-- Cycle counts returned to the host are core busy clocks only: 194 per TRAIN sample, 107 per
-- INFER. A multi-byte command with no byte for TMO_CYCLES clocks is abandoned.
--
-- LEDs: 3:0 prediction of the last TRAIN sample or INFER, 6 UART activity (stretched),
--       7 busy (core running or fetching a sample), 5:4 unused (low). `sw` is reserved and unused by this design.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity top is
  generic (
    LR_SHIFT : integer := 4;
    SEED     : std_logic_vector(31 downto 0) := x"12345678";
    CLK_HZ   : integer := 100_000_000;
    BAUD     : integer := 115200;
    -- inter-byte timeout inside a multi-byte command (default 10 ms at 100 MHz)
    TMO_CYCLES : integer := 1_000_000
  );
  port (
    clk     : in  std_logic;
    rst_n   : in  std_logic;
    uart_rx : in  std_logic;
    uart_tx : out std_logic;
    led     : out std_logic_vector(7 downto 0);
    sw      : in  std_logic_vector(7 downto 0)
  );
end top;

architecture rtl of top is
  type state_t is (S_IDLE, S_L_HI, S_L_LO, S_L_LBL, S_L_PIX, S_T_HI, S_T_LO, S_T_EP, S_I_PIX,
                   S_FETCH, S_LATCH, S_RSTART, S_RWAIT, S_RDONE,
                   S_REPLY, S_SEND_GO, S_SEND_ARM, S_SEND_WAIT);
  signal st : state_t := S_IDLE;

  type rbuf_t is array (0 to 6) of std_logic_vector(7 downto 0);
  signal rbuf : rbuf_t := (others => (others => '0'));
  signal rlen : integer range 1 to 7 := 1;
  signal ridx : integer range 0 to 6 := 0;

  type ibuf_t is array (0 to 63) of std_logic_vector(4 downto 0);
  signal ibuf : ibuf_t := (others => (others => '0'));

  signal rst_s1, rst_s2 : std_logic := '0';
  signal rst : std_logic;

  signal rx_data  : std_logic_vector(7 downto 0);
  signal rx_valid : std_logic;
  signal tx_data  : std_logic_vector(7 downto 0) := (others => '0');
  signal tx_start : std_logic := '0';
  signal tx_busy  : std_logic;

  -- core
  signal core_start : std_logic := '0';
  signal core_op    : std_logic_vector(1 downto 0) := "00";
  signal core_label : std_logic_vector(3 downto 0) := (others => '0');
  signal core_busy  : std_logic;
  signal core_done  : std_logic;
  signal core_pred  : std_logic_vector(3 downto 0);
  signal x_addr     : std_logic_vector(5 downto 0);
  signal x_data     : std_logic_vector(4 downto 0);

  -- sample RAM
  signal ram_we    : std_logic := '0';
  signal ram_waddr : std_logic_vector(16 downto 0) := (others => '0');
  signal ram_wdata : std_logic_vector(4 downto 0) := (others => '0');
  signal ram_raddr : std_logic_vector(16 downto 0);
  signal ram_q     : std_logic_vector(4 downto 0);
  signal lbl_we    : std_logic := '0';
  signal lbl_waddr : std_logic_vector(10 downto 0) := (others => '0');
  signal lbl_wdata : std_logic_vector(3 downto 0) := (others => '0');
  signal lbl_q     : std_logic_vector(3 downto 0);

  -- INFER pixel buffer
  signal ibuf_we    : std_logic := '0';
  signal ibuf_waddr : unsigned(5 downto 0) := (others => '0');
  signal ibuf_din   : std_logic_vector(4 downto 0) := (others => '0');
  signal ibuf_q     : std_logic_vector(4 downto 0) := (others => '0');

  signal train_mode : std_logic := '0';
  signal c_op       : std_logic_vector(1 downto 0) := "00";  -- 00 INIT 01 TRAIN 10 INFER 11 LOAD
  signal idx        : unsigned(10 downto 0) := (others => '0');
  signal pixcnt     : unsigned(6 downto 0) := (others => '0');
  signal smp        : unsigned(15 downto 0) := (others => '0');
  signal cnt        : unsigned(15 downto 0) := (others => '0');
  signal ep         : unsigned(7 downto 0) := (others => '0');
  signal epochs     : unsigned(7 downto 0) := (others => '0');
  signal correct    : unsigned(15 downto 0) := (others => '0');
  signal cyc        : unsigned(31 downto 0) := (others => '0');
  signal pred_reg   : std_logic_vector(3 downto 0) := (others => '0');
  signal stretch    : unsigned(21 downto 0) := (others => '0');
  signal ld_bad     : std_logic := '0';   -- current LOAD has idx >= 2048: consume bytes, reply 'E'
  signal tmo_cnt    : integer range 0 to TMO_CYCLES := 0;
begin
  -- reset synchronizer (rst_n is active low)
  process (clk)
  begin
    if rising_edge(clk) then
      rst_s1 <= rst_n;
      rst_s2 <= rst_s1;
    end if;
  end process;
  rst <= not rst_s2;

  u_rx : entity work.uart_rx
    generic map (CLK_HZ => CLK_HZ, BAUD => BAUD)
    port map (clk => clk, rst => rst, rx => uart_rx, data => rx_data, valid => rx_valid);

  u_tx : entity work.uart_tx
    generic map (CLK_HZ => CLK_HZ, BAUD => BAUD)
    port map (clk => clk, rst => rst, start => tx_start, data => tx_data,
              tx => uart_tx, busy => tx_busy);

  u_ram : entity work.sample_ram
    port map (clk => clk, we => ram_we, waddr => ram_waddr, wdata => ram_wdata,
              raddr => ram_raddr, rdata => ram_q,
              lbl_we => lbl_we, lbl_waddr => lbl_waddr, lbl_wdata => lbl_wdata,
              lbl_raddr => std_logic_vector(smp(10 downto 0)), lbl_rdata => lbl_q);

  ram_raddr <= std_logic_vector(smp(10 downto 0)) & x_addr;

  u_core : entity work.mlp_core
    generic map (LR_SHIFT => LR_SHIFT, SEED => SEED)
    port map (clk => clk, rst => rst, start => core_start, op => core_op,
              label_i => core_label, busy => core_busy, done => core_done, pred => core_pred,
              x_addr => x_addr, x_data => x_data,
              rd_lane => "0000", rd_addr => "0000000", rd_data => open);

  x_data <= ram_q when train_mode = '1' else ibuf_q;

  -- 64-entry INFER pixel buffer (synchronous read, 1-cycle latency)
  process (clk)
  begin
    if rising_edge(clk) then
      if ibuf_we = '1' then
        ibuf(to_integer(ibuf_waddr)) <= ibuf_din;
      end if;
      ibuf_q <= ibuf(to_integer(unsigned(x_addr)));
    end if;
  end process;

  -- command FSM
  process (clk)
  begin
    if rising_edge(clk) then
      ram_we     <= '0';
      lbl_we     <= '0';
      ibuf_we    <= '0';
      tx_start   <= '0';
      core_start <= '0';
      if core_busy = '1' then
        cyc <= cyc + 1;
      end if;

      if rst = '1' then
        st <= S_IDLE;
        cyc <= (others => '0');
      else
        case st is
          when S_IDLE =>
            if rx_valid = '1' then
              case rx_data is
                when x"49" =>  -- 'I'
                  c_op       <= "00";
                  core_op    <= "00";
                  core_label <= "0000";
                  cyc        <= (others => '0');
                  st         <= S_RSTART;
                when x"4C" =>  -- 'L'
                  st <= S_L_HI;
                when x"54" =>  -- 'T'
                  st <= S_T_HI;
                when x"A5" =>
                  pixcnt <= (others => '0');
                  st     <= S_I_PIX;
                when others => null;
              end case;
            end if;

          when S_L_HI =>
            if rx_valid = '1' then
              idx(10 downto 8) <= unsigned(rx_data(2 downto 0));   -- full 11-bit index
              if unsigned(rx_data) > 7 then
                ld_bad <= '1';                                  -- idx >= 2048
              else
                ld_bad <= '0';
              end if;
              st <= S_L_LO;
            end if;
          when S_L_LO =>
            if rx_valid = '1' then
              idx(7 downto 0) <= unsigned(rx_data);
              st <= S_L_LBL;
            end if;
          when S_L_LBL =>
            if rx_valid = '1' then
              lbl_we    <= not ld_bad;
              lbl_waddr <= std_logic_vector(idx);
              if unsigned(rx_data) > 9 then
                lbl_wdata <= "1001";                            -- clamp label to 9
              else
                lbl_wdata <= rx_data(3 downto 0);
              end if;
              pixcnt    <= (others => '0');
              st        <= S_L_PIX;
            end if;
          when S_L_PIX =>
            if rx_valid = '1' then
              ram_we    <= not ld_bad;
              ram_waddr <= std_logic_vector(idx) & std_logic_vector(pixcnt(5 downto 0));
              if unsigned(rx_data) > 16 then
                ram_wdata <= "10000";                           -- clamp pixel to 16
              else
                ram_wdata <= rx_data(4 downto 0);
              end if;
              if pixcnt = 63 then
                c_op <= "11";
                st   <= S_REPLY;
              else
                pixcnt <= pixcnt + 1;
              end if;
            end if;

          when S_T_HI =>
            if rx_valid = '1' then
              cnt(15 downto 8) <= unsigned(rx_data);
              st <= S_T_LO;
            end if;
          when S_T_LO =>
            if rx_valid = '1' then
              cnt(7 downto 0) <= unsigned(rx_data);
              st <= S_T_EP;
            end if;
          when S_T_EP =>
            if rx_valid = '1' then
              epochs     <= unsigned(rx_data);
              if cnt > 2048 then
                cnt <= to_unsigned(2048, 16);                   -- clamp TRAIN cnt to 2048
              end if;
              ep         <= (others => '0');
              smp        <= (others => '0');
              correct    <= (others => '0');
              cyc        <= (others => '0');
              c_op       <= "01";
              core_op    <= "01";
              train_mode <= '1';
              if cnt = 0 or unsigned(rx_data) = 0 then
                st <= S_REPLY;
              else
                st <= S_FETCH;
              end if;
            end if;

          when S_I_PIX =>
            if rx_valid = '1' then
              ibuf_we    <= '1';
              ibuf_waddr <= pixcnt(5 downto 0);
              if unsigned(rx_data) > 16 then
                ibuf_din <= "10000";                            -- clamp pixel to 16
              else
                ibuf_din <= rx_data(4 downto 0);
              end if;
              if pixcnt = 63 then
                c_op       <= "10";
                core_op    <= "10";
                core_label <= "0000";
                train_mode <= '0';
                cyc        <= (others => '0');
                st         <= S_RSTART;
              else
                pixcnt <= pixcnt + 1;
              end if;
            end if;

          when S_FETCH =>   -- label RAM address (smp) settles
            st <= S_LATCH;
          when S_LATCH =>
            core_label <= lbl_q;
            st <= S_RSTART;

          when S_RSTART =>
            core_start <= '1';
            st <= S_RWAIT;
          when S_RWAIT =>
            if core_done = '1' then
              st <= S_RDONE;
            end if;
          when S_RDONE =>
            if c_op /= "00" then
              pred_reg <= core_pred;
            end if;
            if c_op = "01" then
              if (ep + 1 = epochs) and core_pred = core_label then
                correct <= correct + 1;
              end if;
              if smp + 1 < cnt then
                smp <= smp + 1;
                st  <= S_FETCH;
              elsif ep + 1 < epochs then
                smp <= (others => '0');
                ep  <= ep + 1;
                st  <= S_FETCH;
              else
                st <= S_REPLY;
              end if;
            else
              st <= S_REPLY;
            end if;

          when S_REPLY =>
            ridx <= 0;
            case c_op is
              when "01" =>
                rbuf(0) <= x"4B";
                rbuf(1) <= std_logic_vector(cyc(31 downto 24));
                rbuf(2) <= std_logic_vector(cyc(23 downto 16));
                rbuf(3) <= std_logic_vector(cyc(15 downto 8));
                rbuf(4) <= std_logic_vector(cyc(7 downto 0));
                rbuf(5) <= std_logic_vector(correct(15 downto 8));
                rbuf(6) <= std_logic_vector(correct(7 downto 0));
                rlen    <= 7;
              when "10" =>
                rbuf(0) <= "0000" & pred_reg;
                rbuf(1) <= std_logic_vector(cyc(31 downto 24));
                rbuf(2) <= std_logic_vector(cyc(23 downto 16));
                rbuf(3) <= std_logic_vector(cyc(15 downto 8));
                rbuf(4) <= std_logic_vector(cyc(7 downto 0));
                rlen    <= 5;
              when others =>
                if c_op = "11" and ld_bad = '1' then
                  rbuf(0) <= x"45";   -- 'E': LOAD idx >= 2048 ignored
                else
                  rbuf(0) <= x"4B";
                end if;
                rlen    <= 1;
            end case;
            st <= S_SEND_GO;

          when S_SEND_GO =>
            if tx_busy = '0' then
              tx_data  <= rbuf(ridx);
              tx_start <= '1';
              st       <= S_SEND_ARM;
            end if;
          when S_SEND_ARM =>   -- tx_start is high this cycle; busy rises next
            st <= S_SEND_WAIT;
          when S_SEND_WAIT =>
            if tx_busy = '0' then
              if ridx = rlen - 1 then
                st <= S_IDLE;
              else
                ridx <= ridx + 1;
                st   <= S_SEND_GO;
              end if;
            end if;
        end case;

        -- inter-byte timeout: while a multi-byte command is incomplete, no byte for
        -- TMO_CYCLES clocks abandons it (back to IDLE). Placed after the case so it wins.
        case st is
          when S_L_HI | S_L_LO | S_L_LBL | S_L_PIX | S_T_HI | S_T_LO | S_T_EP | S_I_PIX =>
            if rx_valid = '1' then
              tmo_cnt <= 0;
            elsif tmo_cnt = TMO_CYCLES then
              tmo_cnt <= 0;
              st      <= S_IDLE;
            else
              tmo_cnt <= tmo_cnt + 1;
            end if;
          when others =>
            tmo_cnt <= 0;
        end case;
      end if;
    end if;
  end process;

  -- LEDs
  process (clk)
  begin
    if rising_edge(clk) then
      if rx_valid = '1' or tx_start = '1' then
        stretch <= (others => '1');
      elsif stretch /= 0 then
        stretch <= stretch - 1;
      end if;
    end if;
  end process;

  led(3 downto 0) <= pred_reg;
  led(4) <= '0';
  led(5) <= '0';
  led(6) <= '1' when stretch /= 0 else '0';
  led(7) <= '1' when (core_busy = '1' or st = S_FETCH or st = S_LATCH or st = S_RSTART
                      or st = S_RWAIT or st = S_RDONE) else '0';
end rtl;
