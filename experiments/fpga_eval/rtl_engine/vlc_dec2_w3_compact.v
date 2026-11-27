// Ultra-Compact 2-Token/Cycle W3 Zero-Quad VLC Decoder (max code length = ONLY 4 bits!)
// Codes: 00=4x0 (2b), 01=1x0 (2b), 10+s=+-1 (3b), 011+s=+-2 (4b), 111+s=+-3 (4b)
module vlc_tok_w3 (
    input  wire [3:0] win,
    output reg  [2:0] bit_len,
    output reg        is_zq,
    output reg  signed [2:0] wv
);
    always @(*) begin
        if (win[1:0] == 2'b00) begin
            bit_len = 3'd2; is_zq = 1'b1; wv = 3'sd0;
        end else if (win[1:0] == 2'b01) begin
            bit_len = 3'd2; is_zq = 1'b0; wv = 3'sd0;
        end else if (win[1:0] == 2'b10) begin
            bit_len = 3'd3; is_zq = 1'b0; wv = win[2] ? -3'sd1 : 3'sd1;
        end else if (win[2] == 1'b0) begin
            bit_len = 3'd4; is_zq = 1'b0; wv = win[3] ? -3'sd2 : 3'sd2;
        end else begin
            bit_len = 3'd4; is_zq = 1'b0; wv = win[3] ? -3'sd3 : 3'sd3;
        end
    end
endmodule

module vlc_dec2_w3_compact (
    input  wire        clk,
    input  wire        rst,
    input  wire        in_valid,
    input  wire [15:0] in_word,
    output wire        in_ready,
    input  wire        dec_en,
    output reg         out_valid,
    output reg  [1:0]  out_is_zquad,
    output reg  [5:0]  out_w
);
    reg [31:0] bitbuf;
    reg [5:0]  fill; // 0..32

    assign in_ready = (fill <= 6'd16);

    wire [2:0] len0, len1;
    wire zq0, zq1;
    wire signed [2:0] w0, w1;

    vlc_tok_w3 d0 (.win(bitbuf[3:0]), .bit_len(len0), .is_zq(zq0), .wv(w0));
    wire [3:0] win1 = bitbuf[len0 +: 4];
    vlc_tok_w3 d1 (.win(win1), .bit_len(len1), .is_zq(zq1), .wv(w1));

    wire [3:0] tot_len = {1'b0, len0} + {1'b0, len1}; // 4..8 bits
    wire can_dec = dec_en && (fill >= 6'd8);
    wire [31:0] shifted = can_dec ? (bitbuf >> tot_len) : bitbuf;
    wire [5:0]  after_fill = can_dec ? (fill - {2'd0, tot_len}) : fill;
    wire do_refill = in_valid && in_ready;

    always @(posedge clk) begin
        if (rst) begin
            bitbuf <= 32'd0; fill <= 6'd0;
            out_valid <= 1'b0; out_is_zquad <= 2'd0; out_w <= 6'd0;
        end else begin
            out_valid <= can_dec;
            if (can_dec) begin
                out_is_zquad <= {zq1, zq0};
                out_w        <= {w1, w0};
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
