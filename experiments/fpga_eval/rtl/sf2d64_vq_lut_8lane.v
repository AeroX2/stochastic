// SF-2D-64 Gaussian VQ Tile (sfvq.py): 4 pairs = 8 weights/cycle (4.0 bpw + scales, LUT-only)
module sf2d64_vq_lut_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [31:0] w_bytes,   // 4 bytes: each {idx[5:0], s1, s0}
    input  wire [63:0] x_in,      // 8 x signed 8b activations
    output reg  signed [23:0] acc_out
);
    reg [31:0] w_r;
    reg [63:0] x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 32'd0;
            x_r <= 64'd0;
        end else begin
            w_r <= w_bytes;
            x_r <= x_in;
        end
    end

    function [6:0] rom_c0;
        input [5:0] idx;
        begin
            case (idx)
                6'd 0: rom_c0 = 7'd14;
                6'd 1: rom_c0 = 7'd13;
                6'd 2: rom_c0 = 7'd12;
                6'd 3: rom_c0 = 7'd11;
                6'd 4: rom_c0 = 7'd9;
                6'd 5: rom_c0 = 7'd7;
                6'd 6: rom_c0 = 7'd4;
                6'd 7: rom_c0 = 7'd1;
                6'd 8: rom_c0 = 7'd29;
                6'd 9: rom_c0 = 7'd28;
                6'd10: rom_c0 = 7'd26;
                6'd11: rom_c0 = 7'd23;
                6'd12: rom_c0 = 7'd19;
                6'd13: rom_c0 = 7'd14;
                6'd14: rom_c0 = 7'd9;
                6'd15: rom_c0 = 7'd3;
                6'd16: rom_c0 = 7'd45;
                6'd17: rom_c0 = 7'd43;
                6'd18: rom_c0 = 7'd40;
                6'd19: rom_c0 = 7'd35;
                6'd20: rom_c0 = 7'd29;
                6'd21: rom_c0 = 7'd21;
                6'd22: rom_c0 = 7'd13;
                6'd23: rom_c0 = 7'd4;
                6'd24: rom_c0 = 7'd60;
                6'd25: rom_c0 = 7'd58;
                6'd26: rom_c0 = 7'd53;
                6'd27: rom_c0 = 7'd47;
                6'd28: rom_c0 = 7'd38;
                6'd29: rom_c0 = 7'd29;
                6'd30: rom_c0 = 7'd18;
                6'd31: rom_c0 = 7'd6;
                6'd32: rom_c0 = 7'd76;
                6'd33: rom_c0 = 7'd73;
                6'd34: rom_c0 = 7'd67;
                6'd35: rom_c0 = 7'd59;
                6'd36: rom_c0 = 7'd48;
                6'd37: rom_c0 = 7'd36;
                6'd38: rom_c0 = 7'd22;
                6'd39: rom_c0 = 7'd7;
                6'd40: rom_c0 = 7'd91;
                6'd41: rom_c0 = 7'd88;
                6'd42: rom_c0 = 7'd81;
                6'd43: rom_c0 = 7'd71;
                6'd44: rom_c0 = 7'd58;
                6'd45: rom_c0 = 7'd43;
                6'd46: rom_c0 = 7'd27;
                6'd47: rom_c0 = 7'd9;
                6'd48: rom_c0 = 7'd106;
                6'd49: rom_c0 = 7'd102;
                6'd50: rom_c0 = 7'd94;
                6'd51: rom_c0 = 7'd83;
                6'd52: rom_c0 = 7'd68;
                6'd53: rom_c0 = 7'd50;
                6'd54: rom_c0 = 7'd31;
                6'd55: rom_c0 = 7'd10;
                6'd56: rom_c0 = 7'd122;
                6'd57: rom_c0 = 7'd117;
                6'd58: rom_c0 = 7'd108;
                6'd59: rom_c0 = 7'd95;
                6'd60: rom_c0 = 7'd78;
                6'd61: rom_c0 = 7'd58;
                6'd62: rom_c0 = 7'd36;
                6'd63: rom_c0 = 7'd12;
                default: rom_c0 = 7'd0;
            endcase
        end
    endfunction

    function [6:0] rom_c1;
        input [5:0] idx;
        begin
            case (idx)
                6'd 0: rom_c1 = 7'd1;
                6'd 1: rom_c1 = 7'd4;
                6'd 2: rom_c1 = 7'd7;
                6'd 3: rom_c1 = 7'd9;
                6'd 4: rom_c1 = 7'd11;
                6'd 5: rom_c1 = 7'd12;
                6'd 6: rom_c1 = 7'd13;
                6'd 7: rom_c1 = 7'd14;
                6'd 8: rom_c1 = 7'd3;
                6'd 9: rom_c1 = 7'd9;
                6'd10: rom_c1 = 7'd14;
                6'd11: rom_c1 = 7'd19;
                6'd12: rom_c1 = 7'd23;
                6'd13: rom_c1 = 7'd26;
                6'd14: rom_c1 = 7'd28;
                6'd15: rom_c1 = 7'd29;
                6'd16: rom_c1 = 7'd4;
                6'd17: rom_c1 = 7'd13;
                6'd18: rom_c1 = 7'd21;
                6'd19: rom_c1 = 7'd29;
                6'd20: rom_c1 = 7'd35;
                6'd21: rom_c1 = 7'd40;
                6'd22: rom_c1 = 7'd43;
                6'd23: rom_c1 = 7'd45;
                6'd24: rom_c1 = 7'd6;
                6'd25: rom_c1 = 7'd18;
                6'd26: rom_c1 = 7'd29;
                6'd27: rom_c1 = 7'd38;
                6'd28: rom_c1 = 7'd47;
                6'd29: rom_c1 = 7'd53;
                6'd30: rom_c1 = 7'd58;
                6'd31: rom_c1 = 7'd60;
                6'd32: rom_c1 = 7'd7;
                6'd33: rom_c1 = 7'd22;
                6'd34: rom_c1 = 7'd36;
                6'd35: rom_c1 = 7'd48;
                6'd36: rom_c1 = 7'd59;
                6'd37: rom_c1 = 7'd67;
                6'd38: rom_c1 = 7'd73;
                6'd39: rom_c1 = 7'd76;
                6'd40: rom_c1 = 7'd9;
                6'd41: rom_c1 = 7'd27;
                6'd42: rom_c1 = 7'd43;
                6'd43: rom_c1 = 7'd58;
                6'd44: rom_c1 = 7'd71;
                6'd45: rom_c1 = 7'd81;
                6'd46: rom_c1 = 7'd88;
                6'd47: rom_c1 = 7'd91;
                6'd48: rom_c1 = 7'd10;
                6'd49: rom_c1 = 7'd31;
                6'd50: rom_c1 = 7'd50;
                6'd51: rom_c1 = 7'd68;
                6'd52: rom_c1 = 7'd83;
                6'd53: rom_c1 = 7'd94;
                6'd54: rom_c1 = 7'd102;
                6'd55: rom_c1 = 7'd106;
                6'd56: rom_c1 = 7'd12;
                6'd57: rom_c1 = 7'd36;
                6'd58: rom_c1 = 7'd58;
                6'd59: rom_c1 = 7'd78;
                6'd60: rom_c1 = 7'd95;
                6'd61: rom_c1 = 7'd108;
                6'd62: rom_c1 = 7'd117;
                6'd63: rom_c1 = 7'd122;
                default: rom_c1 = 7'd0;
            endcase
        end
    endfunction

    wire signed [15:0] prod [0:7];
    genvar p;
    generate
        for (p = 0; p < 4; p = p + 1) begin : pair
            wire [7:0]  code = w_r[p*8 +: 8];
            wire [5:0]  idx  = code[7:2];
            wire        s1   = code[1];
            wire        s0   = code[0];
            wire signed [7:0] c0 = s0 ? -$signed({1'b0, rom_c0(idx)}) : $signed({1'b0, rom_c0(idx)});
            wire signed [7:0] c1 = s1 ? -$signed({1'b0, rom_c1(idx)}) : $signed({1'b0, rom_c1(idx)});
            wire signed [7:0] x0 = x_r[(2*p)*8 +: 8];
            wire signed [7:0] x1 = x_r[(2*p+1)*8 +: 8];
            (* use_dsp = "no" *) wire signed [15:0] m0 = c0 * x0;
            (* use_dsp = "no" *) wire signed [15:0] m1 = c1 * x1;
            assign prod[2*p]   = m0;
            assign prod[2*p+1] = m1;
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
