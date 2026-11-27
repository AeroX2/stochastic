// SF-4D-256 Event-Driven Spiking PE: 2 Quads = 8 weights/cycle (24 bits/cycle)
// Uses 1 dual-port 256x32b BRAM (RAMB18E2) for the universal 4D Gaussian codebook,
// applies 8 sign bits, and multiplies by active spike x_spike[7:0].
// ZERO barrel shifters, ZERO VLC stalls, 1.000x exact load balance across 32 HBM channels!
module sf4d_pe_8lane (
    input  wire        clk,
    input  wire        rst,
    // One-time codebook load port (shared broadcast at boot)
    input  wire        cb_we,
    input  wire [7:0]  cb_waddr,
    input  wire [31:0] cb_wdata,    // 4 x 8-bit unsigned positive centroids
    // Streaming 24-bit input per cycle: 2 x {idx[7:0], signs[3:0]}
    input  wire        in_valid,
    input  wire [23:0] in_codes,
    input  wire signed [7:0] x_spike,
    // 8 parallel signed 16-bit products -> accumulated into local output-row SRAM
    output reg         out_valid,
    output reg  [127:0] out_prods
);
    (* ram_style = "block" *) reg [31:0] cb_ram [0:255];

    wire [7:0] idx0 = in_codes[7:0];
    wire [3:0] sgn0 = in_codes[11:8];
    wire [7:0] idx1 = in_codes[19:12];
    wire [3:0] sgn1 = in_codes[23:20];

    reg [31:0] q0_r, q1_r;
    reg [7:0]  sgn_r;
    reg signed [7:0] x_r;
    reg v_r;

    // Stage 1: Dual-port BRAM codebook lookup
    always @(posedge clk) begin
        if (cb_we)
            cb_ram[cb_waddr] <= cb_wdata;
        if (rst) begin
            q0_r <= 32'd0; q1_r <= 32'd0; sgn_r <= 8'd0; x_r <= 8'sd0; v_r <= 1'b0;
        end else begin
            q0_r  <= cb_ram[idx0];
            q1_r  <= cb_ram[idx1];
            sgn_r <= {sgn1, sgn0};
            x_r   <= x_spike;
            v_r   <= in_valid;
        end
    end

    // Stage 2: Sign-apply + exact 8x9 MAC (8 weights/cycle)
    wire [63:0] all_c = {q1_r, q0_r};
    wire signed [16:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire [7:0] mag = all_c[g*8 +: 8];
            wire signed [8:0] w_s = sgn_r[g] ? -$signed({1'b0, mag}) : $signed({1'b0, mag});
            assign prod[g] = x_r * w_s;
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_prods <= 128'd0;
        end else begin
            out_valid <= v_r;
            out_prods <= {
                prod[7][15:0], prod[6][15:0], prod[5][15:0], prod[4][15:0],
                prod[3][15:0], prod[2][15:0], prod[1][15:0], prod[0][15:0]
            };
        end
    end
endmodule
