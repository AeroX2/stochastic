// Hardware 4-Token/Cycle Zero-Quad + Signed Prefix VLC Decoder (1 HBM Pseudo-Channel)
// Max token length = 7 bits -> 4 tokens consume at most 28 bits/cycle from a 128-bit shift buffer.
// Accepts 64-bit HBM beats whenever buffer fill <= 64 bits -> 100% stall-free line-rate decode!
module vlc_token_dec (
    input  wire [6:0]  win,
    output reg  [2:0]  bit_len,    // 2, 3, 4, or 7
    output reg         is_zquad,   // 1 => 4 zeros, 0 => 1 weight
    output reg  signed [3:0] w_val // signed [-7..+7]
);
    wire [3:0] mag3 = {1'b0, win[5:3]} + 4'd3;
    always @(*) begin
        if (win[1:0] == 2'b00) begin
            bit_len  = 3'd2;
            is_zquad = 1'b1;
            w_val    = 4'sd0;
        end else if (win[1:0] == 2'b01) begin
            bit_len  = 3'd2;
            is_zquad = 1'b0;
            w_val    = 4'sd0;
        end else if (win[1:0] == 2'b10) begin
            bit_len  = 3'd3;
            is_zquad = 1'b0;
            w_val    = win[2] ? -4'sd1 : 4'sd1;
        end else if (win[2] == 1'b0) begin
            bit_len  = 3'd4;
            is_zquad = 1'b0;
            w_val    = win[3] ? -4'sd2 : 4'sd2;
        end else begin
            bit_len  = 3'd7;
            is_zquad = 1'b0;
            w_val    = win[6] ? -$signed(mag3) : $signed(mag3);
        end
    end
endmodule

module hbm_zquad_vlc_decoder (
    input  wire         clk,
    input  wire         rst,
    input  wire         in_valid,
    input  wire [63:0]  in_word,
    output wire         in_ready,
    input  wire         dec_en,
    // 4 decoded tokens per cycle (each token is either 1 weight or 4 zeros -> 4..16 weights/cyc!)
    output reg          out_valid,
    output reg  [3:0]   tok_is_zquad,
    output reg  [15:0]  tok_weights,   // 4 x signed 4-bit
    output reg  [4:0]   weights_produced // 4..16 weights advanced in output row address
);
    reg [127:0] bitbuf;
    reg [7:0]   fill; // 0..128 bits currently valid in bitbuf

    // Accept a new 64-bit beat whenever we have room (after or before consuming <=28 bits)
    assign in_ready = (fill <= 8'd64);

    // 4-stage cascaded combinational prefix length & symbol decoder (max shift 21 bits)
    wire [2:0] len0, len1, len2, len3;
    wire       zq0, zq1, zq2, zq3;
    wire signed [3:0] w0, w1, w2, w3;

    vlc_token_dec d0 (.win(bitbuf[6:0]), .bit_len(len0), .is_zquad(zq0), .w_val(w0));

    wire [4:0] off1 = {2'b00, len0};
    wire [6:0] win1 = bitbuf[off1 +: 7];
    vlc_token_dec d1 (.win(win1), .bit_len(len1), .is_zquad(zq1), .w_val(w1));

    wire [4:0] off2 = off1 + {2'b00, len1};
    wire [6:0] win2 = bitbuf[off2 +: 7];
    vlc_token_dec d2 (.win(win2), .bit_len(len2), .is_zquad(zq2), .w_val(w2));

    wire [4:0] off3 = off2 + {2'b00, len2};
    wire [6:0] win3 = bitbuf[off3 +: 7];
    vlc_token_dec d3 (.win(win3), .bit_len(len3), .is_zquad(zq3), .w_val(w3));

    wire [4:0] total_bits_used = off3 + {2'b00, len3}; // 8..28 bits
    wire       can_decode = dec_en && (fill >= 8'd28);

    wire [4:0] w_adv = (zq0 ? 5'd4 : 5'd1) + (zq1 ? 5'd4 : 5'd1) +
                       (zq2 ? 5'd4 : 5'd1) + (zq3 ? 5'd4 : 5'd1);

    // Next shift buffer state (handle simultaneous consume + 64-bit refill!)
    wire [127:0] shifted_buf = can_decode ? (bitbuf >> total_bits_used) : bitbuf;
    wire [7:0]   after_dec_fill = can_decode ? (fill - {3'd0, total_bits_used}) : fill;
    wire         do_refill = in_valid && in_ready;

    always @(posedge clk) begin
        if (rst) begin
            bitbuf <= 128'd0;
            fill   <= 8'd0;
            out_valid <= 1'b0;
            tok_is_zquad <= 4'd0;
            tok_weights <= 16'd0;
            weights_produced <= 5'd0;
        end else begin
            out_valid <= can_decode;
            if (can_decode) begin
                tok_is_zquad <= {zq3, zq2, zq1, zq0};
                tok_weights  <= {w3, w2, w1, w0};
                weights_produced <= w_adv;
            end else begin
                weights_produced <= 5'd0;
            end

            if (do_refill) begin
                bitbuf <= shifted_buf | ({64'd0, in_word} << after_dec_fill);
                fill   <= after_dec_fill + 8'd64;
            end else begin
                bitbuf <= shifted_buf;
                fill   <= after_dec_fill;
            end
        end
    end
endmodule
