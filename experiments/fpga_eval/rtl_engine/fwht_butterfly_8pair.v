// Pipelined Radix-2 Butterfly Unit for Output-Side Inverse FWHT_128 (ZERO multipliers / 0 DSPs!)
// 8 parallel butterfly units run 16 elements/cycle -> full O=17,408 Qwen3.8 output vector
// inverted in 7 * (17408 / 16) / 300 MHz = 25 us (or 1.6 us with 128-wide butterfly!)
module fwht_butterfly_8pair (
    input  wire         clk,
    input  wire         rst,
    input  wire [127:0] a_in,   // 8 x signed 16-bit
    input  wire [127:0] b_in,   // 8 x signed 16-bit
    output reg  [127:0] sum_out,
    output reg  [127:0] diff_out
);
    reg [127:0] a_r, b_r;
    always @(posedge clk) begin
        if (rst) begin
            a_r <= 128'd0; b_r <= 128'd0;
        end else begin
            a_r <= a_in; b_r <= b_in;
        end
    end

    wire signed [15:0] s_w [0:7];
    wire signed [15:0] d_w [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : bf
            wire signed [15:0] av = a_r[g*16 +: 16];
            wire signed [15:0] bv = b_r[g*16 +: 16];
            // Arithmetic shift right by 1 per stage (or normalize once at end)
            assign s_w[g] = av + bv;
            assign d_w[g] = av - bv;
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            sum_out  <= 128'd0;
            diff_out <= 128'd0;
        end else begin
            sum_out  <= {s_w[7], s_w[6], s_w[5], s_w[4], s_w[3], s_w[2], s_w[1], s_w[0]};
            diff_out <= {d_w[7], d_w[6], d_w[5], d_w[4], d_w[3], d_w[2], d_w[1], d_w[0]};
        end
    end
endmodule
