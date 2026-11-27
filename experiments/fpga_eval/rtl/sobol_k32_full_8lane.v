// HS-Sobol-SC K=32 Full Tile: 8 lanes (rank->32b Sobol mask ROM + 32b AND + popcount + sign + acc)
module sobol_k32_full_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire [47:0] w_codes,   // 8 x (1 sign + 5b mag)
    input  wire [47:0] x_codes,   // 8 x (1 sign + 5b mag)
    output reg  signed [23:0] acc_out
);
    reg [47:0] w_r, x_r;
    always @(posedge clk) begin
        if (rst) begin
            w_r <= 48'd0;
            x_r <= 48'd0;
        end else begin
            w_r <= w_codes;
            x_r <= x_codes;
        end
    end

    function [31:0] rom_x;
        input [4:0] rank;
        begin
            case (rank)
                5'd 0: rom_x = 32'h00000000;
                5'd 1: rom_x = 32'h00200000;
                5'd 2: rom_x = 32'h00200020;
                5'd 3: rom_x = 32'h20200020;
                5'd 4: rom_x = 32'h20202020;
                5'd 5: rom_x = 32'h20222020;
                5'd 6: rom_x = 32'h20222022;
                5'd 7: rom_x = 32'h22222022;
                5'd 8: rom_x = 32'h22222222;
                5'd 9: rom_x = 32'h22a22222;
                5'd10: rom_x = 32'h22a222a2;
                5'd11: rom_x = 32'ha2a222a2;
                5'd12: rom_x = 32'ha2a2a2a2;
                5'd13: rom_x = 32'ha2aaa2a2;
                5'd14: rom_x = 32'ha2aaa2aa;
                5'd15: rom_x = 32'haaaaa2aa;
                5'd16: rom_x = 32'haabaaaaa;
                5'd17: rom_x = 32'haabaaaba;
                5'd18: rom_x = 32'hbabaaaba;
                5'd19: rom_x = 32'hbabababa;
                5'd20: rom_x = 32'hbabbbaba;
                5'd21: rom_x = 32'hbabbbabb;
                5'd22: rom_x = 32'hbbbbbabb;
                5'd23: rom_x = 32'hbbbbbbbb;
                5'd24: rom_x = 32'hbbfbbbbb;
                5'd25: rom_x = 32'hbbfbbbfb;
                5'd26: rom_x = 32'hfbfbbbfb;
                5'd27: rom_x = 32'hfbfbfbfb;
                5'd28: rom_x = 32'hfbfffbfb;
                5'd29: rom_x = 32'hfbfffbff;
                5'd30: rom_x = 32'hfffffbff;
                5'd31: rom_x = 32'hffffffff;
                default: rom_x = 32'd0;
            endcase
        end
    endfunction
    function [31:0] rom_w;
        input [4:0] rank;
        begin
            case (rank)
                5'd 0: rom_w = 32'h00000000;
                5'd 1: rom_w = 32'h00080000;
                5'd 2: rom_w = 32'h00081000;
                5'd 3: rom_w = 32'h10081000;
                5'd 4: rom_w = 32'h10081008;
                5'd 5: rom_w = 32'h10181008;
                5'd 6: rom_w = 32'h10181808;
                5'd 7: rom_w = 32'h18181808;
                5'd 8: rom_w = 32'h18181818;
                5'd 9: rom_w = 32'h18191818;
                5'd10: rom_w = 32'h18199818;
                5'd11: rom_w = 32'h98199818;
                5'd12: rom_w = 32'h98199819;
                5'd13: rom_w = 32'h98999819;
                5'd14: rom_w = 32'h98999919;
                5'd15: rom_w = 32'h99999919;
                5'd16: rom_w = 32'h999d9999;
                5'd17: rom_w = 32'h999db999;
                5'd18: rom_w = 32'hb99db999;
                5'd19: rom_w = 32'hb99db99d;
                5'd20: rom_w = 32'hb9bdb99d;
                5'd21: rom_w = 32'hb9bdbd9d;
                5'd22: rom_w = 32'hbdbdbd9d;
                5'd23: rom_w = 32'hbdbdbdbd;
                5'd24: rom_w = 32'hbdbfbdbd;
                5'd25: rom_w = 32'hbdbffdbd;
                5'd26: rom_w = 32'hfdbffdbd;
                5'd27: rom_w = 32'hfdbffdbf;
                5'd28: rom_w = 32'hfdfffdbf;
                5'd29: rom_w = 32'hfdffffbf;
                5'd30: rom_w = 32'hffffffbf;
                5'd31: rom_w = 32'hffffffff;
                default: rom_w = 32'd0;
            endcase
        end
    endfunction
    function [5:0] popcount32;
        input [31:0] bits;
        integer i;
        begin
            popcount32 = 6'd0;
            for (i = 0; i < 32; i = i + 1)
                popcount32 = popcount32 + {{5{1'b0}}, bits[i]};
        end
    endfunction

    wire signed [6:0] prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire        ws = w_r[g*6 + 5];
            wire [4:0]  wm = w_r[g*6 +: 5];
            wire        xs = x_r[g*6 + 5];
            wire [4:0]  xm = x_r[g*6 +: 5];
            wire [31:0] mb_w = rom_w(wm);
            wire [31:0] mb_x = rom_x(xm);
            wire [5:0]  pc   = popcount32(mb_w & mb_x);
            wire        neg  = ws ^ xs;
            assign prod[g] = neg ? -$signed({1'b0, pc}) : $signed({1'b0, pc});
        end
    endgenerate

    wire signed [9:0] sum_all =
        (prod[0] + prod[1]) + (prod[2] + prod[3]) +
        (prod[4] + prod[5]) + (prod[6] + prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{14{sum_all[9]}}, sum_all};
    end
endmodule
