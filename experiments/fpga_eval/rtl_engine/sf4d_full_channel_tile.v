// ZERO-OMISSION Integrated SF-4D-256 Event-Driven Spiking Channel Tile
// Includes: (1) Spike threshold comparator |x| >= tau, (2) Dual-port BRAM SF-4D codebook decode,
// (3) Sign-apply + 8-lane DSP48E2 MAC, (4) On-chip output-row accumulator SRAM (8 x 64 = 512 rows),
// (5) Group-128 scale multiplier for final output dequantization!
module sf4d_full_channel_tile (
    input  wire         clk,
    input  wire         rst,
    // Boot-time codebook load
    input  wire         cb_we,
    input  wire [7:0]   cb_waddr,
    input  wire [31:0]  cb_wdata,
    // Spike comparator & active column control
    input  wire signed [7:0]  x_raw,
    input  wire [7:0]         tau_thresh,
    output wire               spike_active,
    // Streaming inner-loop per active spike column
    input  wire         acc_clear,
    input  wire         in_valid,
    input  wire [5:0]   row_grp_addr,  // 0..63 (each address holds 8 output rows -> 512 rows/tile!)
    input  wire [23:0]  in_codes,      // 2 quads = 8 SF-4D weights (12b each)
    input  wire signed [15:0] grp_scale, // Q1.15 group-128 scale factor (applied on readout)
    // Readout port (all 8 scaled output lanes wired out so Yosys cannot trim any lane!)
    input  wire [5:0]   rd_addr,
    output reg  [255:0] rd_scaled_all
);
    // 1. Hardware Spike Comparator (bidirectional |x| >= tau)
    wire [7:0] x_abs = x_raw[7] ? (~x_raw + 8'd1) : x_raw;
    assign spike_active = (x_abs >= tau_thresh);

    // 2. Dual-Port Block RAM SF-4D-256 Codebook
    (* ram_style = "block" *) reg [31:0] cb_ram [0:255];
    reg [31:0] q0_r, q1_r;
    reg [7:0]  sgn_r;
    reg signed [7:0] x_r;
    reg [5:0]  addr_r;
    reg        v_r;

    always @(posedge clk) begin
        if (cb_we) cb_ram[cb_waddr] <= cb_wdata;
        if (rst) begin
            q0_r <= 32'd0; q1_r <= 32'd0; sgn_r <= 8'd0; x_r <= 8'sd0; addr_r <= 6'd0; v_r <= 1'b0;
        end else begin
            q0_r   <= cb_ram[in_codes[7:0]];
            q1_r   <= cb_ram[in_codes[19:12]];
            sgn_r  <= {in_codes[23:20], in_codes[11:8]};
            x_r    <= x_raw;
            addr_r <= row_grp_addr;
            v_r    <= in_valid && spike_active;
        end
    end

    // 3. Sign-Apply + 8-Lane MAC + 4. 8-Bank On-Chip Output Accumulator SRAM (512 rows x 24b)
    // + 5. Group-Scale Post-Accumulation Rescale (shared across all 8 readout lanes!)
    wire [63:0] all_c = {q1_r, q0_r};
    wire signed [31:0] sc_out [0:7];

    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            (* ram_style = "distributed" *) reg signed [23:0] acc_mem [0:63];
            wire [7:0] mag = all_c[g*8 +: 8];
            wire signed [8:0] w_s = sgn_r[g] ? -$signed({1'b0, mag}) : $signed({1'b0, mag});
            wire signed [16:0] prod = x_r * w_s;
            wire signed [23:0] cur = acc_mem[addr_r];
            wire signed [23:0] nxt = acc_clear ? 24'sd0 : (cur + {{7{prod[16]}}, prod});
            always @(posedge clk) begin
                if (v_r || acc_clear)
                    acc_mem[addr_r] <= nxt;
            end
            wire signed [23:0] rd_raw = acc_mem[rd_addr];
            wire signed [39:0] sc = rd_raw * grp_scale;
            assign sc_out[g] = sc[39:8];
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            rd_scaled_all <= 256'd0;
        end else begin
            rd_scaled_all <= {
                sc_out[7], sc_out[6], sc_out[5], sc_out[4],
                sc_out[3], sc_out[2], sc_out[1], sc_out[0]
            };
        end
    end
endmodule
