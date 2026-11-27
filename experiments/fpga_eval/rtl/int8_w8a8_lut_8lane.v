// Exact Signed W8A8 Integer MAC: 8 lanes (LUT-only)
module int8_w8a8_lut_8lane (
    input  wire                clk,
    input  wire                rst,
    input  wire                acc_clear,
    input  wire [63:0]   w_in,
    input  wire [63:0]   x_in,
    output reg  signed [23:0]  acc_out
);
    reg [63:0] w_r;
    reg [63:0] x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 64'd0;
            x_r <= 64'd0;
        end else begin
            w_r <= w_in;
            x_r <= x_in;
        end
    end

    wire signed [15:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire signed [7:0] wv = w_r[g*8 +: 8];
            wire signed [7:0] xv = x_r[g*8 +: 8];
            (* use_dsp = "no" *) wire signed [15:0] p = wv * xv;
            assign prod[g] = p;
        end
    endgenerate

    wire signed [18:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{5{sum_all[18]}}, sum_all};
    end
endmodule
