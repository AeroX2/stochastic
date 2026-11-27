"""Generate synthesizable Verilog-2001 RTL for apples-to-apples FPGA & CMOS gate comparison.

All modules use registered inputs and a registered 24-bit accumulator output so Yosys
cannot optimize away any datapath logic and every design has a well-defined clock-to-clock
pipeline stage.

Modules generated in experiments/fpga_eval/rtl/:
  1. sobol_k32_full_8lane      : HS-Sobol-SC K=32 (rank->mask ROM + 32b AND + popcount), 8 MACs/cyc
  2. sobol_k32_pre_8lane       : HS-Sobol-SC K=32 (pre-expanded bitstreams, pure AND+popcount), 8 MACs/cyc
  3. sobol_k64_pre_8lane       : HS-Sobol-SC K=64 (pre-expanded bitstreams, pure AND+popcount), 8 MACs/cyc
  4. sobol_k32_bitserial_8lane : Classical bit-serial Sobol K=32 (1b AND + up/down counter), 0.25 MACs/cyc
  5. int6_w6a6_lut_8lane       : Exact signed 6x6 INT MAC (LUT-only, no DSPs), 8 MACs/cyc
  6. int6_w6a6_dsp_8lane       : Exact signed 6x6 INT MAC (DSPs allowed), 8 MACs/cyc
  7. int4_w4a8_lut_8lane       : Exact signed 4b-weight x 8b-act MAC (LUT-only), 8 MACs/cyc
  8. int4_w4a8_dsp_8lane       : Exact signed 4b-weight x 8b-act MAC (DSPs allowed), 8 MACs/cyc
  9. int8_w8a8_lut_8lane       : Exact signed 8x8 INT MAC (LUT-only), 8 MACs/cyc
 10. int8_w8a8_dsp_8lane       : Exact signed 8x8 INT MAC (DSPs allowed), 8 MACs/cyc
 11. bitplane_w4a6_64wide      : Exact packed bit-plane 64b AND+popcount+shift-add, 2.667 MACs/cyc
 12. ternary_1p58_8lane        : BitNet 1.58-bit ternary {-1,0,+1} x 8b-act (0 mults), 8 MACs/cyc
 13. tmac_lut_4w_8lane         : T-MAC style LUTRAM lookup (2 groups of 4 weights, 0 mults), 8 MACs/cyc
 14. sf2d64_vq_lut_8lane       : SF-2D-64 Gaussian VQ codebook decode + 8b MAC (LUT-only), 8 MACs/cyc
 15. sf2d64_vq_dsp_8lane       : SF-2D-64 Gaussian VQ codebook decode + 8b MAC (DSPs allowed), 8 MACs/cyc
"""

import math
import os


def bit_reverse(k: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (k & 1)
        k >>= 1
    return r


def make_sobol_k32_tables():
    """Deterministic 2D Hammersley/Sobol-like low-discrepancy (0,5,2)-net on 32 points.

    Uses exact van der Corput base-2 + Gray-code/bit-reversed second coordinate with a
    fixed Cranley-Patterson / XOR scramble so masks have the exact same structural entropy
    as scrambled 2D Sobol in ops.py (no trivial thermometer simplification by Yosys!).
    """
    K = 32
    bits = 5
    # Dimension 1: scrambled bit-reversed van der Corput; Dimension 2: standard Sobol-2 Gray-code
    s1 = 0x15
    s2 = 0x0B
    t1 = []
    t2 = []
    for k in range(K):
        g = k ^ (k >> 1)
        p1 = bit_reverse(k, bits) ^ s1
        p2 = bit_reverse(g, bits) ^ s2
        t1.append((p1 + 0.5) / K)
        t2.append((p2 + 0.5) / K)

    # For each rank r in 0..31, mask bit k is 1 iff (r / 31.0) > t[k]
    def rank_masks(ts):
        masks = []
        for r in range(32):
            val = r / 31.0
            m = 0
            for k, th in enumerate(ts):
                if val > th:
                    m |= (1 << k)
            masks.append(m)
        return masks

    return rank_masks(t1), rank_masks(t2), [int(round(th * 31)) for th in t1], [int(round(th * 31)) for th in t2]


def make_sf2d_centroids():
    """Generate realistic 64 positive 2D Gaussian centroids quantized to 7-bit unsigned [0..127]."""
    # Match radial + angular Lloyd-Max positive-quadrant Gaussian codebook structure
    centroids = []
    for i in range(64):
        ring = i // 8  # 0..7
        ang = i % 8    # 0..7
        r = 14.0 + ring * 15.5
        theta = (ang + 0.5) * (math.pi / 16.0)
        c0 = min(127, max(1, int(round(r * math.cos(theta)))))
        c1 = min(127, max(1, int(round(r * math.sin(theta)))))
        centroids.append((c0, c1))
    return centroids


def popcount_func(width: int) -> str:
    out_bits = int(math.log2(width)) + 1
    lines = [
        f"    function [{out_bits-1}:0] popcount{width};",
        f"        input [{width-1}:0] bits;",
        f"        integer i;",
        f"        begin",
        f"            popcount{width} = {out_bits}'d0;",
        f"            for (i = 0; i < {width}; i = i + 1)",
        f"                popcount{width} = popcount{width} + {{{{{out_bits-1}{{1'b0}}}}, bits[i]}};",
        f"        end",
        f"    endfunction",
    ]
    return "\n".join(lines)


def rom_func(name: str, masks: list[int], width: int) -> str:
    lines = [
        f"    function [{width-1}:0] {name};",
        f"        input [4:0] rank;",
        f"        begin",
        f"            case (rank)",
    ]
    for r, m in enumerate(masks):
        lines.append(f"                5'd{r:2d}: {name} = {width}'h{m:08x};")
    lines.extend([
        f"                default: {name} = {width}'d0;",
        f"            endcase",
        f"        end",
        f"    endfunction",
    ])
    return "\n".join(lines)


def write_rtl_suite(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    m_x, m_w, th_x, th_w = make_sobol_k32_tables()
    sf2d = make_sf2d_centroids()

    files = {}

    # 1. sobol_k32_full_8lane
    files["sobol_k32_full_8lane.v"] = f"""// HS-Sobol-SC K=32 Full Tile: 8 lanes (rank->32b Sobol mask ROM + 32b AND + popcount + sign + acc)
module sobol_k32_full_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [47:0] w_codes,   // 8 x (1 sign + 5b mag)
    input  wire [47:0] x_codes,   // 8 x (1 sign + 5b mag)
    output reg  signed [23:0] acc_out
);
    reg [47:0] w_r, x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 48'd0;
            x_r <= 48'd0;
        end else begin
            w_r <= w_codes;
            x_r <= x_codes;
        end
    end

{rom_func("rom_x", m_x, 32)}
{rom_func("rom_w", m_w, 32)}
{popcount_func(32)}

    wire signed [6:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire        ws = w_r[g*6 + 5];
            wire [4:0]  wm = w_r[g*6 +: 5];
            wire        xs = x_r[g*6 + 5];
            wire [4:0]  xm = x_r[g*6 +: 5];
            wire [31:0] mb_w = rom_w(wm);
            wire [31:0] mb_x = rom_x(xm);
            wire [5:0]  pc   = popcount32(mb_w & mb_x);
            wire        neg  = ws ^ xs;
            assign prod[g] = neg ? -$signed({{1'b0, pc}}) : $signed({{1'b0, pc}});
        end
    endgenerate

    wire signed [9:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{14{{sum_all[9]}}}}, sum_all}};
    end
endmodule
"""

    # 2. sobol_k32_pre_8lane (best-case lower bound: masks already expanded!)
    files["sobol_k32_pre_8lane.v"] = f"""// HS-Sobol-SC K=32 Pre-Expanded Lower Bound: 8 lanes (pure 32b AND + popcount + sign + acc)
module sobol_k32_pre_8lane (
    input  wire         clk,
    input  wire         rst,
    input  wire         acc_clear,
    input  wire [255:0] w_bits,   // 8 x 32b pre-expanded bitstreams
    input  wire [7:0]   w_signs,
    input  wire [255:0] x_bits,   // 8 x 32b pre-expanded bitstreams
    input  wire [7:0]   x_signs,
    output reg  signed [23:0] acc_out
);
    reg [255:0] wb_r, xb_r;
    reg [7:0]   ws_r, xs_r;
    always @(posedge clk) begin
        if (rst) begin
            wb_r <= 256'd0; xb_r <= 256'd0;
            ws_r <= 8'd0;   xs_r <= 8'd0;
        end else begin
            wb_r <= w_bits; xb_r <= x_bits;
            ws_r <= w_signs; xs_r <= x_signs;
        end
    end

{popcount_func(32)}

    wire signed [6:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire [5:0] pc  = popcount32(wb_r[g*32 +: 32] & xb_r[g*32 +: 32]);
            wire       neg = ws_r[g] ^ xs_r[g];
            assign prod[g] = neg ? -$signed({{1'b0, pc}}) : $signed({{1'b0, pc}});
        end
    endgenerate

    wire signed [9:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{14{{sum_all[9]}}}}, sum_all}};
    end
endmodule
"""

    # 3. sobol_k64_pre_8lane (best-case lower bound for K=64)
    files["sobol_k64_pre_8lane.v"] = f"""// HS-Sobol-SC K=64 Pre-Expanded Lower Bound: 8 lanes (pure 64b AND + popcount + sign + acc)
module sobol_k64_pre_8lane (
    input  wire         clk,
    input  wire         rst,
    input  wire         acc_clear,
    input  wire [511:0] w_bits,
    input  wire [7:0]   w_signs,
    input  wire [511:0] x_bits,
    input  wire [7:0]   x_signs,
    output reg  signed [23:0] acc_out
);
    reg [511:0] wb_r, xb_r;
    reg [7:0]   ws_r, xs_r;
    always @(posedge clk) begin
        if (rst) begin
            wb_r <= 512'd0; xb_r <= 512'd0;
            ws_r <= 8'd0;   xs_r <= 8'd0;
        end else begin
            wb_r <= w_bits; xb_r <= x_bits;
            ws_r <= w_signs; xs_r <= x_signs;
        end
    end

{popcount_func(64)}

    wire signed [7:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire [6:0] pc  = popcount64(wb_r[g*64 +: 64] & xb_r[g*64 +: 64]);
            wire       neg = ws_r[g] ^ xs_r[g];
            assign prod[g] = neg ? -$signed({{1'b0, pc}}) : $signed({{1'b0, pc}});
        end
    endgenerate

    wire signed [10:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{13{{sum_all[10]}}}}, sum_all}};
    end
endmodule
"""

    # 4. sobol_k32_bitserial_8lane (classical bit-serial SC: 1b AND + up/down counter over 32 cycles)
    th_x_cases = "\n".join(f"            5'd{i:2d}: th_x = 5'd{v};" for i, v in enumerate(th_x))
    th_w_cases = "\n".join(f"            5'd{i:2d}: th_w = 5'd{v};" for i, v in enumerate(th_w))
    files["sobol_k32_bitserial_8lane.v"] = f"""// Classical Bit-Serial HS-Sobol-SC K=32: 8 lanes, 32 cycles per 8 MACs (= 0.25 MACs/cycle)
// Uses 1-bit comparator + 1-bit AND + signed up/down accumulator per cycle.
module sobol_k32_bitserial_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire        load_codes,
    input  wire [47:0] w_codes,
    input  wire [47:0] x_codes,
    output reg  signed [23:0] acc_out
);
    reg [47:0] w_r, x_r;
    reg [4:0]  step;
    always @(posedge clk) begin
        if (rst) begin
            w_r  <= 48'd0;
            x_r  <= 48'd0;
            step <= 5'd0;
        end else begin
            if (load_codes) begin
                w_r  <= w_codes;
                x_r  <= x_codes;
                step <= 5'd0;
            end else begin
                step <= step + 5'd1;
            end
        end
    end

    reg [4:0] th_x, th_w;
    always @(*) begin
        case (step)
{th_x_cases}
            default: th_x = 5'd0;
        endcase
        case (step)
{th_w_cases}
            default: th_w = 5'd0;
        endcase
    end

    wire signed [1:0] bit_prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire       ws = w_r[g*6 + 5];
            wire [4:0] wm = w_r[g*6 +: 5];
            wire       xs = x_r[g*6 + 5];
            wire [4:0] xm = x_r[g*6 +: 5];
            wire       bw = (wm > th_w);
            wire       bx = (xm > th_x);
            wire       hit = bw & bx;
            wire       neg = ws ^ xs;
            assign bit_prod[g] = hit ? (neg ? -2'sd1 : 2'sd1) : 2'sd0;
        end
    endgenerate

    wire signed [4:0] cyc_sum =
        (bit_prod[0] + bit_prod[1]) + (bit_prod[2] + bit_prod[3]) +
        (bit_prod[4] + bit_prod[5]) + (bit_prod[6] + bit_prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{19{{cyc_sum[4]}}}}, cyc_sum}};
    end
endmodule
"""

    # 5-10. Exact integer MACs (W6A6, W4A8, W8A8), both LUT-only and DSP-enabled
    def make_int_mac(mod_name: str, wb: int, xb: int, use_dsp: bool) -> str:
        pb = wb + xb
        sb = pb + 3
        attr = '(* use_dsp = "no" *) ' if not use_dsp else ''
        ext = 24 - sb
        return f"""// Exact Signed W{wb}A{xb} Integer MAC: 8 lanes ({'DSP-allowed' if use_dsp else 'LUT-only'})
module {mod_name} (
    input  wire                clk,
    input  wire                rst,
    input  wire                acc_clear,
    input  wire [{8*wb-1}:0]   w_in,
    input  wire [{8*xb-1}:0]   x_in,
    output reg  signed [23:0]  acc_out
);
    reg [{8*wb-1}:0] w_r;
    reg [{8*xb-1}:0] x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= {8*wb}'d0;
            x_r <= {8*xb}'d0;
        end else begin
            w_r <= w_in;
            x_r <= x_in;
        end
    end

    wire signed [{pb-1}:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire signed [{wb-1}:0] wv = w_r[g*{wb} +: {wb}];
            wire signed [{xb-1}:0] xv = x_r[g*{xb} +: {xb}];
            {attr}wire signed [{pb-1}:0] p = wv * xv;
            assign prod[g] = p;
        end
    endgenerate

    wire signed [{sb-1}:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{{ext}{{sum_all[{sb-1}]}}}}, sum_all}};
    end
endmodule
"""

    files["int6_w6a6_lut_8lane.v"] = make_int_mac("int6_w6a6_lut_8lane", 6, 6, False)
    files["int6_w6a6_dsp_8lane.v"] = make_int_mac("int6_w6a6_dsp_8lane", 6, 6, True)
    files["int4_w4a8_lut_8lane.v"] = make_int_mac("int4_w4a8_lut_8lane", 4, 8, False)
    files["int4_w4a8_dsp_8lane.v"] = make_int_mac("int4_w4a8_dsp_8lane", 4, 8, True)
    files["int8_w8a8_lut_8lane.v"] = make_int_mac("int8_w8a8_lut_8lane", 8, 8, False)
    files["int8_w8a8_dsp_8lane.v"] = make_int_mac("int8_w8a8_dsp_8lane", 8, 8, True)

    # 11. Exact Packed Bit-Plane Popcount (Claude A1): 64 weights packed per uint64!
    # For W4A6: 4x6 = 24 cycles for 64 exact MACs => 2.667 MACs/cycle. Zero multipliers!
    files["bitplane_w4a6_64wide.v"] = f"""// Exact Packed Bit-Plane Popcount MAC (Claude A1): 64 weights in parallel per bit-plane pair
// W4A6 requires 4x6 = 24 cycles per 64 weights => 2.667 exact MACs/cycle, ZERO multipliers!
module bitplane_w4a6_64wide (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [63:0] w_plane,
    input  wire [63:0] x_plane,
    input  wire [3:0]  shift_amt,  // bit-plane power-of-2 shift (0..9)
    input  wire        sub_flag,   // 1 if sign bit-plane XOR is negative
    output reg  signed [23:0] acc_out
);
    reg [63:0] wp_r, xp_r;
    reg [3:0]  sh_r;
    reg        sub_r;
    always @(posedge clk) begin
        if (rst) begin
            wp_r <= 64'd0; xp_r <= 64'd0;
            sh_r <= 4'd0;  sub_r <= 1'b0;
        end else begin
            wp_r <= w_plane; xp_r <= x_plane;
            sh_r <= shift_amt; sub_r <= sub_flag;
        end
    end

{popcount_func(64)}

    wire [6:0]  pc = popcount64(wp_r & xp_r);
    wire [15:0] shifted = {{9'd0, pc}} << sh_r;
    wire signed [16:0] term = sub_r ? -$signed({{1'b0, shifted}}) : $signed({{1'b0, shifted}});

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{7{{term[16]}}}}, term}};
    end
endmodule
"""

    # 12. BitNet 1.58-bit Ternary MAC: 8 lanes, ZERO multipliers, 1.58-2.0 bpw!
    files["ternary_1p58_8lane.v"] = """// BitNet 1.58-bit Ternary MAC: 8 lanes, w in {-1, 0, +1} x signed 8-bit activation (0 mults!)
module ternary_1p58_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [15:0] w_trits,   // 8 x 2b: 00=0, 01=+1, 11=-1
    input  wire [63:0] x_in,      // 8 x signed 8b
    output reg  signed [23:0] acc_out
);
    reg [15:0] w_r;
    reg [63:0] x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 16'd0;
            x_r <= 64'd0;
        end else begin
            w_r <= w_trits;
            x_r <= x_in;
        end
    end

    wire signed [8:0] term [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire [1:0]       tr = w_r[g*2 +: 2];
            wire signed [7:0] xv = x_r[g*8 +: 8];
            wire signed [8:0] xe = {xv[7], xv};
            assign term[g] = (tr == 2'b01) ?  xe :
                             (tr == 2'b11) ? -xe : 9'sd0;
        end
    endgenerate

    wire signed [11:0] sum_all =
        (term[0] + term[1]) + (term[2] + term[3]) +
        (term[4] + term[5]) + (term[6] + term[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{12{sum_all[11]}}, sum_all};
    end
endmodule
"""

    # 13. T-MAC style LUTRAM Lookup MAC: 2 groups of 4 weights (8 MACs/cycle, ZERO multipliers!)
    # Each group of 4 weights indexes a 64-entry (6-bit address -> maps directly to Xilinx LUT6 RAM64X1D!)
    # precomputed activation sum table (e.g., 4 ternary weights = 81 states / 3 ternary = 27 / 4 1.5-bit = 64).
    files["tmac_lut_4w_8lane.v"] = """// T-MAC Style LUT-Based Inference Tile: 2 x 64-entry LUTRAMs (4 weights/lookup = 8 MACs/cycle, 0 mults!)
// Precomputed activation partial sums are written once per token into distributed LUTRAM,
// then streamed across all output rows with ZERO multipliers.
module tmac_lut_4w_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    // Per-token LUT write port (amortized over thousands of output rows)
    input  wire        lut_we,
    input  wire [5:0]  lut_waddr,
    input  wire signed [11:0] lut0_wdata,
    input  wire signed [11:0] lut1_wdata,
    // Inner-loop weight indices: 6 bits per 4-weight group (1.5 bpw!)
    input  wire [5:0]  idx0,
    input  wire [5:0]  idx1,
    output reg  signed [23:0] acc_out
);
    (* ram_style = "distributed" *) reg signed [11:0] lut0 [0:63];
    (* ram_style = "distributed" *) reg signed [11:0] lut1 [0:63];

    reg [5:0] idx0_r, idx1_r;
    always @(posedge clk) begin
        if (lut_we) begin
            lut0[lut_waddr] <= lut0_wdata;
            lut1[lut_waddr] <= lut1_wdata;
        end
        if (rst) begin
            idx0_r <= 6'd0;
            idx1_r <= 6'd0;
        end else begin
            idx0_r <= idx0;
            idx1_r <= idx1;
        end
    end

    wire signed [11:0] v0 = lut0[idx0_r];
    wire signed [11:0] v1 = lut1[idx1_r];
    wire signed [12:0] sum_all = v0 + v1;

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{11{sum_all[12]}}, sum_all};
    end
endmodule
"""

    # 14 & 15. SF-2D-64 Vector Quantization (from sfvq.py!): 4 pairs = 8 weights/cycle (4.0 bpw)
    # 6-bit index -> 64-entry codebook ROM gives (c0[6:0], c1[6:0]), apply 2 sign bits, MAC with 8b act.
    sf2d_c0_cases = "\n".join(f"                6'd{i:2d}: rom_c0 = 7'd{c0};" for i, (c0, _c1) in enumerate(sf2d))
    sf2d_c1_cases = "\n".join(f"                6'd{i:2d}: rom_c1 = 7'd{c1};" for i, (_c0, c1) in enumerate(sf2d))

    def make_sf2d(mod_name: str, use_dsp: bool) -> str:
        attr = '(* use_dsp = "no" *) ' if not use_dsp else ''
        return f"""// SF-2D-64 Gaussian VQ Tile (sfvq.py): 4 pairs = 8 weights/cycle (4.0 bpw + scales, {'DSP-allowed' if use_dsp else 'LUT-only'})
module {mod_name} (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [31:0] w_bytes,   // 4 bytes: each {{idx[5:0], s1, s0}}
    input  wire [63:0] x_in,      // 8 x signed 8b activations
    output reg  signed [23:0] acc_out
);
    reg [31:0] w_r;
    reg [63:0] x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 32'd0;
            x_r <= 64'd0;
        end else begin
            w_r <= w_bytes;
            x_r <= x_in;
        end
    end

    function [6:0] rom_c0;
        input [5:0] idx;
        begin
            case (idx)
{sf2d_c0_cases}
                default: rom_c0 = 7'd0;
            endcase
        end
    endfunction

    function [6:0] rom_c1;
        input [5:0] idx;
        begin
            case (idx)
{sf2d_c1_cases}
                default: rom_c1 = 7'd0;
            endcase
        end
    endfunction

    wire signed [15:0] prod [0:7];
    genvar p;
    generate
        for (p = 0; p < 4; p = p + 1) begin : pair
            wire [7:0]  code = w_r[p*8 +: 8];
            wire [5:0]  idx  = code[7:2];
            wire        s1   = code[1];
            wire        s0   = code[0];
            wire signed [7:0] c0 = s0 ? -$signed({{1'b0, rom_c0(idx)}}) : $signed({{1'b0, rom_c0(idx)}});
            wire signed [7:0] c1 = s1 ? -$signed({{1'b0, rom_c1(idx)}}) : $signed({{1'b0, rom_c1(idx)}});
            wire signed [7:0] x0 = x_r[(2*p)*8 +: 8];
            wire signed [7:0] x1 = x_r[(2*p+1)*8 +: 8];
            {attr}wire signed [15:0] m0 = c0 * x0;
            {attr}wire signed [15:0] m1 = c1 * x1;
            assign prod[2*p]   = m0;
            assign prod[2*p+1] = m1;
        end
    endgenerate

    wire signed [18:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{{{5{{sum_all[18]}}}}, sum_all}};
    end
endmodule
"""

    files["sf2d64_vq_lut_8lane.v"] = make_sf2d("sf2d64_vq_lut_8lane", False)
    files["sf2d64_vq_dsp_8lane.v"] = make_sf2d("sf2d64_vq_dsp_8lane", True)

    for fname, content in files.items():
        with open(os.path.join(out_dir, fname), "w") as f:
            f.write(content)
    print(f"Generated {len(files)} Verilog RTL modules in {out_dir}")


if __name__ == "__main__":
    write_rtl_suite(os.path.join(os.path.dirname(__file__), "rtl"))
