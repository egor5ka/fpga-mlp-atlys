-- Self-checking testbench for top over a fast serial link (one bit = 16 clocks).
-- Replays build/vectors/top_trace.txt (python/export_top_trace.py, from the bit-exact model):
--   * INIT answers 'K'; abandoned LOAD/INFER/TRAIN commands time out and the FSM recovers
--   * LOAD of N_TRAIN samples at idx 0..N-1; idx 256 and 2047 must not alias; idx >= 2048 -> 'E'
--   * INFER with the initial weights (before TRAIN): class and cycle count
--   * TRAIN: exact cycle count and the correct count of the last epoch
--   * INFER after TRAIN: class and cycle count, plus a pixel-clamp case (pixel > 16 acts as 16)
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_top is
  generic (
    TRACE_FILE : string  := "build/vectors/top_trace.txt";
    -- Core busy clocks per sample as counted by top; tb_mlp_core measures start to done,
    -- which is 2 clocks more (196 / 109).
    TRAIN_CYC  : integer := 194;
    INFER_CYC  : integer := 107
  );
end tb_top;

architecture sim of tb_top is
  constant CLK_T          : time    := 10 ns;
  constant TB_CLK_HZ      : integer := 100_000_000;
  constant TB_BAUD        : integer := TB_CLK_HZ / 16;   -- 16 clocks per bit
  constant BIT_T          : time    := 16 * CLK_T;
  constant TB_TMO_CYCLES  : integer := 4_000;            -- inter-byte timeout, 25 byte times
  constant MAXS           : integer := 32;

  signal clk      : std_logic := '0';
  signal rst_n    : std_logic := '0';
  signal uart_rx  : std_logic := '1';
  signal uart_tx  : std_logic;
  signal led      : std_logic_vector(7 downto 0);
  signal sw       : std_logic_vector(7 downto 0) := (others => '0');
  signal finished : boolean := false;

  type bytes_t is array (0 to 31) of std_logic_vector(7 downto 0);
  signal rbytes : bytes_t := (others => (others => '0'));
  signal rcount : integer := 0;

  type int_arr is array (natural range <>) of integer;
begin
  clk <= not clk after CLK_T / 2 when not finished else clk;

  dut : entity work.top
    generic map (CLK_HZ => TB_CLK_HZ, BAUD => TB_BAUD, TMO_CYCLES => TB_TMO_CYCLES)
    port map (clk => clk, rst_n => rst_n, uart_rx => uart_rx, uart_tx => uart_tx,
              led => led, sw => sw);

  -- serial decoder on uart_tx
  decoder : process
    variable b : std_logic_vector(7 downto 0);
  begin
    wait until falling_edge(uart_tx);
    wait for BIT_T * 3 / 2;
    for i in 0 to 7 loop
      b(i) := uart_tx;
      wait for BIT_T;
    end loop;
    assert uart_tx = '1' report "framing error: stop bit not high" severity failure;
    rbytes(rcount mod 32) <= b;
    rcount <= rcount + 1;
  end process;

  stim : process
    file f : text;
    variable l : line;
    variable v : integer;
    variable n_train, n_ep, exp_corr, n_inf : integer := 0;
    variable tr_px  : int_arr(0 to MAXS * 64 - 1) := (others => 0);
    variable tr_lbl : int_arr(0 to MAXS - 1) := (others => 0);
    variable in_px  : int_arr(0 to MAXS * 64 - 1) := (others => 0);
    variable in_cls : int_arr(0 to MAXS - 1) := (others => 0);
    variable in_pre : int_arr(0 to MAXS - 1) := (others => 0);
    variable cyc, corr, c0, cls : integer;

    procedure send_byte(b : std_logic_vector(7 downto 0)) is
    begin
      uart_rx <= '0';
      wait for BIT_T;
      for i in 0 to 7 loop
        uart_rx <= b(i);
        wait for BIT_T;
      end loop;
      uart_rx <= '1';
      wait for BIT_T;
    end procedure;

    procedure send_int(x : integer) is
    begin
      send_byte(std_logic_vector(to_unsigned(x, 8)));
    end procedure;

    procedure expect_after_cmd(start_count : integer; n : integer; tmo : time) is
    begin
      if rcount < start_count + n then
        wait until rcount >= start_count + n for tmo;
      end if;
      assert rcount >= start_count + n report "timeout waiting for reply bytes" severity failure;
      wait for 2 * BIT_T;   -- no extra bytes beyond the expected length
      assert rcount = start_count + n report "reply longer than expected" severity failure;
    end procedure;

    -- LOAD sample: pix source array + base; fill_val >= 0 sends that value for every pixel instead
    procedure do_load(idx : integer; lbl : integer; src : int_arr; base : integer;
                      fill_val : integer; expect_ch : std_logic_vector(7 downto 0)) is
      variable c : integer;
    begin
      c := rcount;
      send_byte(x"4C");
      send_int(idx / 256);
      send_int(idx mod 256);
      send_int(lbl);
      for i in 0 to 63 loop
        if fill_val >= 0 then send_int(fill_val); else send_int(src(base + i)); end if;
      end loop;
      expect_after_cmd(c, 1, 2 ms);
      assert rbytes(c mod 32) = expect_ch
        report "LOAD idx " & integer'image(idx) & ": wrong reply byte" severity failure;
    end procedure;

    procedure get_cyc(c : integer; first : integer; variable r : out integer) is
      variable a : integer := 0;
    begin
      for i in 0 to 3 loop
        a := a * 256 + to_integer(unsigned(rbytes((c + first + i) mod 32)));
      end loop;
      r := a;
    end procedure;

    procedure do_infer(base : integer; clamp_hi : boolean; variable cl : out integer;
                       variable cy : out integer) is
      variable c : integer;
    begin
      c := rcount;
      send_byte(x"A5");
      for i in 0 to 63 loop
        if clamp_hi and in_px(base + i) = 16 then
          send_int(255);
        else
          send_int(in_px(base + i));
        end if;
      end loop;
      expect_after_cmd(c, 5, 2 ms);
      cl := to_integer(unsigned(rbytes(c mod 32)));
      get_cyc(c, 1, cy);
    end procedure;
  begin
    -- ---------------- stimulus data ----------------
    file_open(f, TRACE_FILE, read_mode);
    readline(f, l);
    read(l, v);                       -- LR_SHIFT
    read(l, v);                       -- SEED
    read(l, n_train); read(l, n_ep); read(l, exp_corr); read(l, n_inf);
    assert n_train <= MAXS and n_inf <= MAXS report "trace too large" severity failure;
    for s in 0 to n_train - 1 loop
      readline(f, l);
      read(l, tr_lbl(s));
      for i in 0 to 63 loop read(l, tr_px(s * 64 + i)); end loop;
    end loop;
    for s in 0 to n_inf - 1 loop
      readline(f, l);
      read(l, in_pre(s));
      read(l, in_cls(s));
      for i in 0 to 63 loop read(l, in_px(s * 64 + i)); end loop;
    end loop;
    file_close(f);

    rst_n <= '0';
    wait for 200 ns;
    rst_n <= '1';
    wait for 1 us;

    -- ---------------- INIT ----------------
    c0 := rcount;
    send_byte(x"49");
    expect_after_cmd(c0, 1, 2 ms);
    assert rbytes(c0 mod 32) = x"4B" report "INIT: expected 'K'" severity failure;

    -- ---------------- inter-byte timeout: abandoned commands, then INIT must answer -------
    c0 := rcount;
    send_byte(x"4C"); send_int(0); send_int(5);                  -- 'L' cut short
    wait for 3 * TB_TMO_CYCLES * CLK_T;
    send_byte(x"49");
    expect_after_cmd(c0, 1, 2 ms);
    assert rbytes(c0 mod 32) = x"4B" report "timeout (LOAD): no recovery" severity failure;
    c0 := rcount;
    send_byte(x"A5"); for i in 0 to 9 loop send_int(3); end loop; -- INFER cut short
    wait for 3 * TB_TMO_CYCLES * CLK_T;
    send_byte(x"54"); send_int(0);                                 -- TRAIN cut short
    wait for 3 * TB_TMO_CYCLES * CLK_T;
    send_byte(x"49");
    expect_after_cmd(c0, 1, 2 ms);
    assert rbytes(c0 mod 32) = x"4B" report "timeout (INFER/TRAIN): no recovery" severity failure;

    -- ---------------- LOAD ----------------
    for s in 0 to n_train - 1 loop
      do_load(s, tr_lbl(s), tr_px, s * 64, -1, x"4B");
    end loop;
    -- idx_hi /= 0 samples with junk data must not alias onto idx 0..n-1 (idx mod 256 = 0, 255)
    do_load(256,  200, tr_px, 0, 255, x"4B");   -- pixels > 16 and label > 9 are clamped
    do_load(2047, 9, tr_px, 0, 16, x"4B");
    -- idx >= 2048 is ignored and answered with 'E' (would alias idx 0 if idx_hi bit 3 dropped)
    do_load(2048, 3, tr_px, 0, 16, x"45");

    -- ---------------- INFER with the initial weights ----------------
    for s in 0 to n_inf - 1 loop
      do_infer(s * 64, false, cls, cyc);
      assert cls = in_pre(s)
        report "INFER before TRAIN [" & integer'image(s) & "]: class " & integer'image(cls) &
               " /= expected " & integer'image(in_pre(s)) severity failure;
      assert cyc = INFER_CYC
        report "INFER before TRAIN: cycles " & integer'image(cyc) & " /= " &
               integer'image(INFER_CYC) severity failure;
    end loop;

    -- ---------------- TRAIN ----------------
    c0 := rcount;
    send_byte(x"54");
    send_int(n_train / 256);
    send_int(n_train mod 256);
    send_int(n_ep);
    expect_after_cmd(c0, 7, 5 ms);
    assert rbytes(c0 mod 32) = x"4B" report "TRAIN: expected 'K'" severity failure;
    get_cyc(c0, 1, cyc);
    corr := to_integer(unsigned(rbytes((c0 + 5) mod 32))) * 256
            + to_integer(unsigned(rbytes((c0 + 6) mod 32)));
    report "TRAIN cycles=" & integer'image(cyc) & " correct=" & integer'image(corr);
    assert cyc = n_train * n_ep * TRAIN_CYC
      report "TRAIN: cycles " & integer'image(cyc) & " /= " &
             integer'image(n_train * n_ep * TRAIN_CYC) severity failure;
    assert corr = exp_corr
      report "TRAIN: correct " & integer'image(corr) & " /= python " &
             integer'image(exp_corr) severity failure;

    -- ---------------- INFER ----------------
    for s in 0 to n_inf - 1 loop
      do_infer(s * 64, false, cls, cyc);
      report "INFER[" & integer'image(s) & "] class=" & integer'image(cls) &
             " cycles=" & integer'image(cyc);
      assert cls = in_cls(s)
        report "INFER[" & integer'image(s) & "]: class " & integer'image(cls) &
               " /= expected " & integer'image(in_cls(s)) severity failure;
      assert cyc = INFER_CYC
        report "INFER: cycles " & integer'image(cyc) & " /= " & integer'image(INFER_CYC)
        severity failure;
    end loop;
    -- pixel clamp: every pixel equal to 16 is sent as 255 and must still give the same class
    do_infer(0, true, cls, cyc);
    assert cls = in_cls(0) report "INFER clamp: class changed" severity failure;

    report "PASS";
    finished <= true;
    wait;
  end process;
end sim;
