// BitNet 1.58-bit Ternary MAC: 8 lanes, w in {-1, 0, +1} x signed 8-bit activation (0 mults!)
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
