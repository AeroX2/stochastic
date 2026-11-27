// HS-Sobol-SC K=64 Pre-Expanded Lower Bound: 8 lanes (pure 64b AND + popcount + sign + acc)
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

    function [6:0] popcount64;
        input [63:0] bits;
        integer i;
        begin
            popcount64 = 7'd0;
            for (i = 0; i < 64; i = i + 1)
                popcount64 = popcount64 + {{6{1'b0}}, bits[i]};
        end
    endfunction

    wire signed [7:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire [6:0] pc  = popcount64(wb_r[g*64 +: 64] & xb_r[g*64 +: 64]);
            wire       neg = ws_r[g] ^ xs_r[g];
            assign prod[g] = neg ? -$signed({1'b0, pc}) : $signed({1'b0, pc});
        end
    endgenerate

    wire signed [10:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{13{sum_all[10]}}, sum_all};
    end
endmodule
