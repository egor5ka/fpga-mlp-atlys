-- Bit-exact self-checking testbench for mlp_core against build/vectors/hw_trace.txt
-- (python/export_hw_trace.py, from the golden model python/hw_model.py). Checks:
--   * the forward prediction of every TRAIN step
--   * all weights and biases after training, read back through the debug port
--   * the prediction of every INFER with the trained weights
-- Also reports cycles per op, start pulse to done pulse (196 TRAIN / 109 INFER).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_mlp_core is
  generic (
    LR_SHIFT_G : natural := 4;
    SEED_G     : std_logic_vector(31 downto 0) := x"12345678";
    TRACE_FILE : string := "build/vectors/hw_trace.txt"
  );
end entity tb_mlp_core;

architecture sim of tb_mlp_core is
  constant CLK_PERIOD : time := 10 ns;
  signal clk : std_logic := '0';
  signal rst : std_logic := '1';
  signal sim_done : boolean := false;

  signal start   : std_logic := '0';
  signal op      : std_logic_vector(1 downto 0) := "00";
  signal label_i : std_logic_vector(3 downto 0) := (others => '0');
  signal busy, done : std_logic;
  signal pred    : std_logic_vector(3 downto 0);
  signal x_addr  : std_logic_vector(5 downto 0);
  signal x_data  : std_logic_vector(4 downto 0) := (others => '0');
  signal rd_lane : std_logic_vector(3 downto 0) := (others => '0');
  signal rd_addr : std_logic_vector(6 downto 0) := (others => '0');
  signal rd_data : std_logic_vector(23 downto 0);

  type px_t is array (0 to 63) of integer;
  signal px_mem : px_t := (others => 0);

  type int_vec is array (natural range <>) of integer;
  type int_ptr is access int_vec;

  signal cyc : natural := 0;
begin
  clk <= not clk after CLK_PERIOD / 2 when not sim_done else '0';

  dut : entity work.mlp_core
    generic map (LR_SHIFT => LR_SHIFT_G, SEED => SEED_G)
    port map (clk => clk, rst => rst, start => start, op => op, label_i => label_i,
              busy => busy, done => done, pred => pred, x_addr => x_addr, x_data => x_data,
              rd_lane => rd_lane, rd_addr => rd_addr, rd_data => rd_data);

  -- pixel memory, 1-cycle read latency
  process (clk)
  begin
    if rising_edge(clk) then
      x_data <= std_logic_vector(to_unsigned(px_mem(to_integer(unsigned(x_addr))), 5));
      cyc <= cyc + 1;
    end if;
  end process;

  stim : process
    file f : text;
    variable l : line;
    variable n_train, n_test, hdr_lr, hdr_seed : integer;
    variable t_label, t_pred, t_px, t_w, t_b2, t_tpred, t_tpx : int_ptr;
    variable errs, cmp_train, cmp_w, cmp_test : natural := 0;
    variable c0 : natural;
    variable tr_cyc, inf_cyc, tr_max, inf_max : natural := 0;
    variable got_pred : integer;
    variable got : integer;
    variable shown : natural := 0;

    procedure rd_int(variable r : out integer) is
    begin
      read(l, r);
    end procedure;

    procedure set_px(base : integer; variable arr : int_ptr) is
    begin
      for i in 0 to 63 loop
        px_mem(i) <= arr(base + i);
      end loop;
      wait until rising_edge(clk);
    end procedure;

    -- pulse start, wait for done; returns cycle count (start edge to done edge) and pred
    procedure run_op(opc : std_logic_vector(1 downto 0); lbl : integer;
                     variable ncyc : out natural; variable p : out integer) is
      variable guard : natural := 0;
    begin
      wait until rising_edge(clk);
      op <= opc; label_i <= std_logic_vector(to_unsigned(lbl, 4)); start <= '1';
      c0 := cyc;
      wait until rising_edge(clk);
      start <= '0';
      loop
        wait until rising_edge(clk);
        exit when done = '1';
        guard := guard + 1;
        assert guard < 20000 report "timeout waiting for done" severity failure;
      end loop;
      ncyc := cyc - c0;
      p := to_integer(unsigned(pred));
      wait until rising_edge(clk);
      assert done = '0' report "done is longer than 1 cycle" severity failure;
      assert busy = '0' report "busy still high after done" severity failure;
    end procedure;

    procedure read_word(lane : integer; addr : integer; variable w : out integer) is
    begin
      wait until rising_edge(clk);
      rd_lane <= std_logic_vector(to_unsigned(lane, 4));
      rd_addr <= std_logic_vector(to_unsigned(addr, 7));
      wait until rising_edge(clk);
      wait for 1 ns;
      w := to_integer(signed(rd_data));
    end procedure;

    procedure note_err(msg : string) is
    begin
      errs := errs + 1;
      if shown < 10 then
        shown := shown + 1;
        report msg severity error;
      end if;
    end procedure;

    variable ncyc : natural;
  begin
    rst <= '1';
    for i in 0 to 4 loop wait until rising_edge(clk); end loop;
    rst <= '0';
    for i in 0 to 4 loop wait until rising_edge(clk); end loop;

    file_open(f, TRACE_FILE, read_mode);
    readline(f, l);
    rd_int(hdr_lr); rd_int(hdr_seed); rd_int(n_train); rd_int(n_test);
    report "trace: LR_SHIFT=" & integer'image(hdr_lr) & " SEED=" & integer'image(hdr_seed) &
           " N_TRAIN=" & integer'image(n_train) & " N_TEST=" & integer'image(n_test);
    assert hdr_lr = LR_SHIFT_G
      report "LR_SHIFT mismatch: trace=" & integer'image(hdr_lr) &
             " DUT=" & integer'image(LR_SHIFT_G)
      severity failure;
    assert hdr_seed = to_integer(signed(SEED_G))
      report "SEED mismatch: trace=" & integer'image(hdr_seed) &
             " DUT=" & integer'image(to_integer(signed(SEED_G)))
      severity failure;

    t_label := new int_vec(0 to n_train - 1);
    t_pred  := new int_vec(0 to n_train - 1);
    t_px    := new int_vec(0 to n_train * 64 - 1);
    for s in 0 to n_train - 1 loop
      readline(f, l);
      rd_int(t_label(s)); rd_int(t_pred(s));
      for i in 0 to 63 loop rd_int(t_px(s * 64 + i)); end loop;
    end loop;
    t_w := new int_vec(0 to 16 * 75 - 1);
    for j in 0 to 15 loop
      readline(f, l);
      for a in 0 to 74 loop rd_int(t_w(j * 75 + a)); end loop;
    end loop;
    t_b2 := new int_vec(0 to 9);
    readline(f, l);
    for k in 0 to 9 loop rd_int(t_b2(k)); end loop;
    t_tpred := new int_vec(0 to n_test - 1);
    t_tpx   := new int_vec(0 to n_test * 64 - 1);
    for s in 0 to n_test - 1 loop
      readline(f, l);
      rd_int(t_tpred(s));
      for i in 0 to 63 loop rd_int(t_tpx(s * 64 + i)); end loop;
    end loop;
    file_close(f);

    -- INIT
    run_op("00", 0, ncyc, got_pred);
    report "INIT cycles: " & integer'image(ncyc);

    -- TRAIN
    for s in 0 to n_train - 1 loop
      set_px(s * 64, t_px);
      run_op("01", t_label(s), ncyc, got_pred);
      tr_cyc := tr_cyc + ncyc;
      if ncyc > tr_max then tr_max := ncyc; end if;
      cmp_train := cmp_train + 1;
      if got_pred /= t_pred(s) then
        note_err("TRAIN pred mismatch sample " & integer'image(s) & " expected " &
                 integer'image(t_pred(s)) & " got " & integer'image(got_pred));
      end if;
    end loop;
    report "TRAIN pred compared: " & integer'image(cmp_train) &
           ", mismatches so far: " & integer'image(errs);

    -- weights
    shown := 0;
    for j in 0 to 15 loop
      for a in 0 to 74 loop
        read_word(j, a, got);
        cmp_w := cmp_w + 1;
        if got /= t_w(j * 75 + a) then
          note_err("WEIGHT mismatch lane " & integer'image(j) & " addr " & integer'image(a) &
                   " expected " & integer'image(t_w(j * 75 + a)) & " got " & integer'image(got));
        end if;
      end loop;
    end loop;
    for k in 0 to 9 loop
      read_word(0, 75 + k, got);
      cmp_w := cmp_w + 1;
      if got /= t_b2(k) then
        note_err("B2 mismatch k " & integer'image(k) & " expected " & integer'image(t_b2(k)) &
                 " got " & integer'image(got));
      end if;
    end loop;
    report "weights/biases compared: " & integer'image(cmp_w);

    -- INFER
    shown := 0;
    for s in 0 to n_test - 1 loop
      set_px(s * 64, t_tpx);
      run_op("10", 0, ncyc, got_pred);
      inf_cyc := inf_cyc + ncyc;
      if ncyc > inf_max then inf_max := ncyc; end if;
      cmp_test := cmp_test + 1;
      if got_pred /= t_tpred(s) then
        note_err("INFER pred mismatch sample " & integer'image(s) & " expected " &
                 integer'image(t_tpred(s)) & " got " & integer'image(got_pred));
      end if;
    end loop;

    report "cycles per TRAIN: " & integer'image(tr_cyc / n_train) &
           " (max " & integer'image(tr_max) & "), per INFER: " & integer'image(inf_cyc / n_test) &
           " (max " & integer'image(inf_max) & ")";
    assert errs = 0 report "FAIL: " & integer'image(errs) & " mismatches" severity failure;
    report "PASS: " & integer'image(cmp_train) & " train preds, " & integer'image(cmp_w) &
           " weights, " & integer'image(cmp_test) & " test preds bit-exact";
    sim_done <= true;
    wait;
  end process;
end architecture sim;
