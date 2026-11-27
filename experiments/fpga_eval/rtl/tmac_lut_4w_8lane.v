// T-MAC Style LUT-Based Inference Tile: 2 x 64-entry LUTRAMs (4 weights/lookup = 8 MACs/cycle, 0 mults!)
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
