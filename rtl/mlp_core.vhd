-- Trainable 64-16-10 fixed-point MLP core (docs/hw_spec.md): 16 lanes (mlp_lane, one multiplier
-- each) plus a central unit with the sequencer, adder tree, shared sigmoid ROM, B2, d2 and argmax.
-- Busy clocks: 194 per TRAIN sample, 107 per INFER (start pulse to done pulse is 2 more).
-- Timing convention: the sequencer writes "issue" registers (i_*); the cycle in which they are
-- visible is stage t. Lane and central pipelines count their latencies from stage t.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.mlp_pkg.all;
use work.sigmoid_lut_pkg.all;

entity mlp_core is
  generic (
    LR_SHIFT : natural range 4 to 8 := 4;
    SEED     : std_logic_vector(31 downto 0) := x"12345678"
  );
  port (
    clk     : in  std_logic;
    rst     : in  std_logic;
    start   : in  std_logic;
    op      : in  std_logic_vector(1 downto 0);   -- 00 INIT, 01 TRAIN, 10 INFER
    label_i : in  std_logic_vector(3 downto 0);
    busy    : out std_logic;
    done    : out std_logic;
    pred    : out std_logic_vector(3 downto 0);
    x_addr  : out std_logic_vector(5 downto 0);
    x_data  : in  std_logic_vector(4 downto 0);   -- valid one clock after x_addr
    rd_lane : in  std_logic_vector(3 downto 0);
    rd_addr : in  std_logic_vector(6 downto 0);
    rd_data : out std_logic_vector(23 downto 0)   -- valid one clock after rd_lane/rd_addr
  );
end entity mlp_core;

architecture rtl of mlp_core is
  type state_t is (S_IDLE, S_INIT, S_INITZ, S_B1R, S_L1, S_H, S_L2, S_TAIL, S_G1, S_E, S_W2U,
                   S_D1, S_G2, S_B1U, S_W1U, S_DRAIN, S_DONE);
  signal st    : state_t := S_IDLE;
  signal cnt   : unsigned(6 downto 0) := (others => '0');
  signal op_r  : std_logic_vector(1 downto 0) := "00";
  signal label_r : unsigned(3 downto 0) := (others => '0');
  signal busy_r, done_r : std_logic := '0';
  signal pred_r : unsigned(3 downto 0) := (others => '0');

  -- INIT
  signal rng : unsigned(31 downto 0) := (others => '0');
  signal il  : unsigned(3 downto 0) := (others => '0');
  signal im  : unsigned(6 downto 0) := (others => '0');
  signal i_init_we   : std_logic_vector(15 downto 0) := (others => '0');
  signal i_init_addr : unsigned(6 downto 0) := (others => '0');
  signal i_init_data : std_logic_vector(23 downto 0) := (others => '0');

  -- issue registers (stage t)
  signal i_raddr : unsigned(6 downto 0) := (others => '0');
  signal i_mode  : std_logic_vector(3 downto 0) := M_NOP;
  signal i_first : std_logic := '0';
  signal i_x     : unsigned(5 downto 0) := (others => '0');
  signal i_k     : unsigned(3 downto 0) := (others => '0');
  signal i_l2v   : std_logic := '0';
  signal hs_v    : std_logic := '0';
  signal hs_j    : unsigned(3 downto 0) := (others => '0');
  signal l_raddr : unsigned(6 downto 0);

  -- lane connections
  type prod_arr_t is array (0 to 15) of signed(35 downto 0);
  type z_arr_t    is array (0 to 15) of unsigned(9 downto 0);
  type rd_arr_t   is array (0 to 15) of std_logic_vector(23 downto 0);
  signal lane_prod : prod_arr_t;
  signal lane_z    : z_arr_t;
  signal lane_rd   : rd_arr_t;
  signal h_ld      : std_logic_vector(15 downto 0);
  signal bc_r      : signed(13 downto 0) := (others => '0');

  -- sigmoid ROM
  signal rom_addr_r : unsigned(9 downto 0) := (others => '0');
  signal rom_dout   : unsigned(12 downto 0) := (others => '0');
  signal hsv : std_logic_vector(1 to 2) := (others => '0');
  signal hsj : unsigned(7 downto 0) := (others => '0');   -- hsj(3..0)=stage 1, (7..4)=stage 2

  -- layer 2 pipeline
  type k_arr_t  is array (1 to 10) of unsigned(3 downto 0);
  type s40_arr_t is array (natural range <>) of signed(39 downto 0);
  signal pv : std_logic_vector(1 to 10) := (others => '0');
  signal pk : k_arr_t := (others => (others => '0'));
  signal s1 : s40_arr_t(0 to 7);
  signal s2 : s40_arr_t(0 to 3);
  signal s3 : s40_arr_t(0 to 1);
  signal s4, s5 : signed(39 downto 0) := (others => '0');
  signal best_v : signed(39 downto 0) := (others => '0');
  signal best_k : unsigned(3 downto 0) := (others => '0');

  type d2_arr_t is array (0 to 9) of signed(13 downto 0);
  type b2_arr_t is array (0 to 9) of signed(23 downto 0);
  signal d2 : d2_arr_t := (others => (others => '0'));
  signal b2 : b2_arr_t := (others => (others => '0'));

  signal rd_lane_r : unsigned(3 downto 0) := (others => '0');
  signal rd_addr_r : unsigned(6 downto 0) := (others => '0');
begin
  busy   <= busy_r;
  done   <= done_r;
  pred   <= std_logic_vector(pred_r);
  x_addr <= std_logic_vector(i_x);

  l_raddr <= i_raddr when busy_r = '1' else unsigned(rd_addr);

  gen_lanes : for j in 0 to 15 generate
    u_lane : entity work.mlp_lane
      generic map (LR_SHIFT => LR_SHIFT)
      port map (clk => clk, rst => rst,
                init_we => i_init_we(j), init_addr => i_init_addr, init_data => i_init_data,
                raddr => l_raddr, mode => i_mode, first => i_first,
                x_data => x_data, bc => bc_r,
                h_ld => h_ld(j), h_in => rom_dout,
                rd_data => lane_rd(j), z_addr => lane_z(j), prod => lane_prod(j));
    h_ld(j) <= '1' when hsv(2) = '1' and hsj(7 downto 4) = to_unsigned(j, 4) else '0';
  end generate;

  ---------------------------------------------------------------------------
  -- sequencer
  ---------------------------------------------------------------------------
  process (clk)
    variable rn : unsigned(31 downto 0);
    variable u  : unsigned(17 downto 0);
    variable w  : unsigned(18 downto 0);
    variable wv : signed(23 downto 0);
  begin
    if rising_edge(clk) then
      done_r    <= '0';
      i_mode    <= M_NOP;
      i_first   <= '0';
      i_l2v     <= '0';
      i_k       <= (others => '0');
      hs_v      <= '0';
      i_init_we <= (others => '0');

      if rst = '1' then
        st <= S_IDLE;
        busy_r <= '0';
      else
        case st is
          when S_IDLE =>
            if start = '1' then
              label_r <= unsigned(label_i);
              op_r    <= op;
              cnt     <= (others => '0');
              if op = "00" then
                st <= S_INIT; busy_r <= '1';
                rng <= unsigned(SEED); il <= (others => '0'); im <= (others => '0');
              elsif op = "01" or op = "10" then
                st <= S_B1R; busy_r <= '1';
              end if;
            end if;

          when S_INIT =>
            -- one random number per cycle: lane il, entry im (0..63 W1, 64..73 W2)
            rn := rng xor shift_left(rng, 13);
            rn := rn xor shift_right(rn, 17);
            rn := rn xor shift_left(rn, 5);
            rng <= rn;
            i_init_we(to_integer(il)) <= '1';
            if im < 64 then
              u := rn(17 downto 0);
              u(17) := not u(17);
              wv := resize(signed(u), 24);
              i_init_addr <= im;
            else
              w := rn(18 downto 0);
              w(18) := not w(18);
              wv := resize(signed(w), 24);
              i_init_addr <= im + 1;          -- 64..73 -> 65..74
            end if;
            i_init_data <= std_logic_vector(wv);
            if im = 73 then
              im <= (others => '0');
              if il = 15 then
                st <= S_INITZ;
              else
                il <= il + 1;
              end if;
            else
              im <= im + 1;
            end if;

          when S_INITZ =>                      -- all biases to zero
            i_init_we   <= (others => '1');
            i_init_addr <= to_unsigned(64, 7);
            i_init_data <= (others => '0');
            b2 <= (others => (others => '0'));
            st <= S_DONE;

          when S_B1R =>
            i_mode  <= M_B1R;
            i_raddr <= to_unsigned(64, 7);
            cnt <= (others => '0');
            st  <= S_L1;

          when S_L1 =>
            i_mode  <= M_L1;
            i_raddr <= cnt;
            i_x     <= cnt(5 downto 0);
            if cnt = 0 then i_first <= '1'; end if;
            if cnt = 63 then
              cnt <= (others => '0'); st <= S_H;
            else
              cnt <= cnt + 1;
            end if;

          when S_H =>                          -- sigmoid of the 16 hidden pre-activations
            if cnt >= 5 and cnt <= 20 then
              hs_v <= '1';
              hs_j <= resize(cnt - 5, 4);
            end if;
            if cnt = 21 then
              cnt <= (others => '0'); st <= S_L2;
            else
              cnt <= cnt + 1;
            end if;

          when S_L2 =>
            i_mode  <= M_L2;
            i_raddr <= cnt + 65;
            i_l2v   <= '1';
            i_k     <= cnt(3 downto 0);
            if cnt = 9 then
              cnt <= (others => '0');
              if op_r = "10" then st <= S_TAIL; else st <= S_G1; end if;
            else
              cnt <= cnt + 1;
            end if;

          when S_TAIL =>                       -- wait for the last argmax update
            if cnt = 8 then
              st <= S_DONE;
            else
              cnt <= cnt + 1;
            end if;

          when S_G1 =>                         -- hd = h*(4096-h)>>12, then one idle cycle
            if cnt = 0 then
              i_mode <= M_HD;
              cnt <= to_unsigned(1, 7);
            else
              cnt <= (others => '0'); st <= S_E;
            end if;

          when S_E =>
            i_mode  <= M_E;
            i_raddr <= cnt + 65;
            i_k     <= cnt(3 downto 0);
            if cnt = 0 then i_first <= '1'; end if;
            if cnt = 9 then
              cnt <= (others => '0'); st <= S_W2U;
            else
              cnt <= cnt + 1;
            end if;

          when S_W2U =>
            i_mode  <= M_W2U;
            i_raddr <= cnt + 65;
            i_k     <= cnt(3 downto 0);
            if cnt = 9 then
              cnt <= (others => '0'); st <= S_D1;
            else
              cnt <= cnt + 1;
            end if;

          when S_D1 =>
            i_mode <= M_D1;
            for k in 0 to 9 loop              -- B2[k] = sat(B2[k] - rshr(d2[k], LR_SHIFT-8), 24)
              b2(k) <= sat(resize(b2(k), 28) - rshr(d2(k), LR_SHIFT - 8, 28), 24);
            end loop;
            cnt <= (others => '0');
            st <= S_G2;

          when S_G2 =>                         -- wait for d1
            if cnt = 2 then
              st <= S_B1U;
            else
              cnt <= cnt + 1;
            end if;

          when S_B1U =>
            i_mode  <= M_B1U;
            i_raddr <= to_unsigned(64, 7);
            cnt <= (others => '0');
            st  <= S_W1U;

          when S_W1U =>
            i_mode  <= M_W1U;
            i_raddr <= cnt;
            i_x     <= cnt(5 downto 0);
            if cnt = 63 then
              cnt <= (others => '0'); st <= S_DRAIN;
            else
              cnt <= cnt + 1;
            end if;

          when S_DRAIN =>                      -- let the last weight writes complete
            if cnt = 4 then
              st <= S_DONE;
            else
              cnt <= cnt + 1;
            end if;

          when S_DONE =>
            done_r <= '1';
            busy_r <= '0';
            pred_r <= best_k;
            st <= S_IDLE;
        end case;
      end if;
    end if;
  end process;

  ---------------------------------------------------------------------------
  -- broadcast d2[k] to the lanes (valid at stage t+1)
  ---------------------------------------------------------------------------
  process (clk)
  begin
    if rising_edge(clk) then
      bc_r <= d2(to_integer(i_k));
    end if;
  end process;

  ---------------------------------------------------------------------------
  -- shared sigmoid ROM, hidden-load pipeline, layer-2 adder tree, argmax, d2
  ---------------------------------------------------------------------------
  process (clk)
  begin
    if rising_edge(clk) then
      -- hidden activations: hs_v/hs_j pick lane hs_j's z for the ROM address register; the ROM
      -- output register follows one clock later. hsv(2)/hsj(7:4) is hs_v/hs_j delayed two clocks,
      -- which is when rom_dout holds that lane's sigmoid, so h_ld loads it into the lane.
      hsv(1) <= hs_v;  hsv(2) <= hsv(1);
      hsj(3 downto 0) <= hs_j;  hsj(7 downto 4) <= hsj(3 downto 0);

      pv(1) <= i_l2v;  pk(1) <= i_k;
      for n in 2 to 10 loop
        pv(n) <= pv(n-1);  pk(n) <= pk(n-1);
      end loop;

      -- adder tree, registered at the end of stages t+3 .. t+7, free running
      for n in 0 to 7 loop
        s1(n) <= resize(lane_prod(2*n), 40) + resize(lane_prod(2*n+1), 40);
      end loop;
      for n in 0 to 3 loop
        s2(n) <= s1(2*n) + s1(2*n+1);
      end loop;
      for n in 0 to 1 loop
        s3(n) <= s2(2*n) + s2(2*n+1);
      end loop;
      s4 <= s3(0) + s3(1);
      s5 <= s4 + shift_left(resize(b2(to_integer(pk(7))), 40), 6);   -- acc2 (26 fraction bits)

      -- ROM address: hidden z or output acc2
      if hs_v = '1' then
        rom_addr_r <= lane_z(to_integer(hs_j));
      elsif pv(8) = '1' then
        rom_addr_r <= lut_addr(s5(39 downto 20));
      end if;
      rom_dout <= to_unsigned(SIGMOID_LUT(to_integer(rom_addr_r)), 13);

      -- argmax (strict > keeps the lowest index on ties)
      if pv(8) = '1' then
        if pk(8) = 0 or s5 > best_v then
          best_v <= s5;
          best_k <= pk(8);
        end if;
      end if;

      -- d2[k] = o[k] - t[k]
      if pv(10) = '1' then
        if pk(10) = label_r then
          d2(to_integer(pk(10))) <= signed(resize(rom_dout, 14)) - to_signed(4096, 14);
        else
          d2(to_integer(pk(10))) <= signed(resize(rom_dout, 14));
        end if;
      end if;
    end if;
  end process;

  ---------------------------------------------------------------------------
  -- debug readback
  ---------------------------------------------------------------------------
  process (clk)
  begin
    if rising_edge(clk) then
      rd_lane_r <= unsigned(rd_lane);
      rd_addr_r <= unsigned(rd_addr);
    end if;
  end process;

  process (rd_addr_r, rd_lane_r, lane_rd, b2)
    variable bi : integer;
  begin
    bi := to_integer(rd_addr_r) - 75;
    if bi >= 0 and bi <= 9 then
      rd_data <= std_logic_vector(b2(bi));
    elsif bi > 9 then
      rd_data <= (others => '0');
    else
      rd_data <= lane_rd(to_integer(rd_lane_r));
    end if;
  end process;
end architecture rtl;
