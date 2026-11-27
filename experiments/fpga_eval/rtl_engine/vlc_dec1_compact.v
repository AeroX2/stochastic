// Ultra-Compact 1-Token/Cycle Zero-Quad VLC Decoder (W4, max 7b code, 32-bit shift buffer)
// Accepts 16-bit substream refill beats -> consumes ~3.3-3.6 bits/cycle (~1.5-2.0 weights/cyc)
module vlc_dec1_compact (
    input  wire        clk,
    input  wire        rst,
    input  wire        in_valid,
    input  wire [15:0] in_word,
    output wire        in_ready,
    input  wire        dec_en,
    output reg         out_valid,
    output reg         out_is_zquad,
    output reg  signed [3:0] out_w
);
    reg [31:0] bitbuf;
    reg [5:0]  fill; // 0..32

    assign in_ready = (fill <= 6'd16);

    wire [6:0] win = bitbuf[6:0];
    wire [3:0] mag3 = {1'b0, win[5:3]} + 4'd3;
    reg  [2:0] bit_len;
    reg        is_zq;
    reg signed [3:0] wv;

    always @(*) begin
        if (win[1:0] == 2'b00) begin
            bit_len = 3'd2; is_zq = 1'b1; wv = 4'sd0;
        end else if (win[1:0] == 2'b01) begin
            bit_len = 3'd2; is_zq = 1'b0; wv = 4'sd0;
        end else if (win[1:0] == 2'b10) begin
            bit_len = 3'd3; is_zq = 1'b0; wv = win[2] ? -4'sd1 : 4'sd1;
        end else if (win[2] == 1'b0) begin
            bit_len = 3'd4; is_zq = 1'b0; wv = win[3] ? -4'sd2 : 4'sd2;
        end else begin
            bit_len = 3'd7; is_zq = 1'b0; wv = win[6] ? -$signed(mag3) : $signed(mag3);
        end
    end

    wire can_dec = dec_en && (fill >= 6'd7);
    wire [31:0] shifted = can_dec ? (bitbuf >> bit_len) : bitbuf;
    wire [5:0]  after_fill = can_dec ? (fill - {3'd0, bit_len}) : fill;
    wire        do_refill = in_valid && in_ready;

    always @(posedge clk) begin
        if (rst) begin
            bitbuf <= 32'd0; fill <= 6'd0;
            out_valid <= 1'b0; out_is_zquad <= 1'b0; out_w <= 4'sd0;
        end else begin
            out_valid <= can_dec;
            if (can_dec) begin
                out_is_zquad <= is_zq;
                out_w        <= wv;
            end
            if (do_refill) begin
                bitbuf <= shifted | ({16'd0, in_word} << after_fill);
                fill   <= after_fill + 6'd16;
            end else begin
                bitbuf <= shifted;
                fill   <= after_fill;
            end
        end
    end
endmodule
