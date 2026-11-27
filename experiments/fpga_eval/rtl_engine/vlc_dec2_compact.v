// Compact 2-Token/Cycle Zero-Quad VLC Decoder (W4, max 14b/cyc, 48-bit shift buffer)
module vlc_tok_small (
    input  wire [6:0] win,
    output reg  [2:0] bit_len,
    output reg        is_zq,
    output reg  signed [3:0] wv
);
    wire [3:0] mag3 = {1'b0, win[5:3]} + 4'd3;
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
endmodule

module vlc_dec2_compact (
    input  wire        clk,
    input  wire        rst,
    input  wire        in_valid,
    input  wire [31:0] in_word,
    output wire        in_ready,
    input  wire        dec_en,
    output reg         out_valid,
    output reg  [1:0]  out_is_zquad,
    output reg  [7:0]  out_w
);
    reg [63:0] bitbuf;
    reg [6:0]  fill; // 0..64

    assign in_ready = (fill <= 7'd32);

    wire [2:0] len0, len1;
    wire zq0, zq1;
    wire signed [3:0] w0, w1;

    vlc_tok_small d0 (.win(bitbuf[6:0]), .bit_len(len0), .is_zq(zq0), .wv(w0));
    wire [6:0] win1 = bitbuf[len0 +: 7];
    vlc_tok_small d1 (.win(win1), .bit_len(len1), .is_zq(zq1), .wv(w1));

    wire [3:0] tot_len = {1'b0, len0} + {1'b0, len1};
    wire can_dec = dec_en && (fill >= 7'd14);
    wire [63:0] shifted = can_dec ? (bitbuf >> tot_len) : bitbuf;
    wire [6:0]  after_fill = can_dec ? (fill - {3'd0, tot_len}) : fill;
    wire do_refill = in_valid && in_ready;

    always @(posedge clk) begin
        if (rst) begin
            bitbuf <= 64'd0; fill <= 7'd0;
            out_valid <= 1'b0; out_is_zquad <= 2'd0; out_w <= 8'd0;
        end else begin
            out_valid <= can_dec;
            if (can_dec) begin
                out_is_zquad <= {zq1, zq0};
                out_w        <= {w1, w0};
            end
            if (do_refill) begin
                bitbuf <= shifted | ({32'd0, in_word} << after_fill);
                fill   <= after_fill + 7'd32;
            end else begin
                bitbuf <= shifted;
                fill   <= after_fill;
            end
        end
    end
endmodule
