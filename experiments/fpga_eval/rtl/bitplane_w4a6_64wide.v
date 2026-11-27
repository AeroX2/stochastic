// Exact Packed Bit-Plane Popcount MAC (Claude A1): 64 weights in parallel per bit-plane pair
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

    function [6:0] popcount64;
        input [63:0] bits;
        integer i;
        begin
            popcount64 = 7'd0;
            for (i = 0; i < 64; i = i + 1)
                popcount64 = popcount64 + {{6{1'b0}}, bits[i]};
        end
    endfunction

    wire [6:0]  pc = popcount64(wp_r & xp_r);
    wire [15:0] shifted = {9'd0, pc} << sh_r;
    wire signed [16:0] term = sub_r ? -$signed({1'b0, shifted}) : $signed({1'b0, shifted});

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{7{term[16]}}, term};
    end
endmodule
