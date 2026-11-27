// Classical Bit-Serial HS-Sobol-SC K=32: 8 lanes, 32 cycles per 8 MACs (= 0.25 MACs/cycle)
// Uses 1-bit comparator + 1-bit AND + signed up/down accumulator per cycle.
module sobol_k32_bitserial_8lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire        load_codes,
    input  wire [47:0] w_codes,
    input  wire [47:0] x_codes,
    output reg  signed [23:0] acc_out
);
    reg [47:0] w_r, x_r;
    reg [4:0]  step;
    always @(posedge clk) begin
        if (rst) begin
            w_r  <= 48'd0;
            x_r  <= 48'd0;
            step <= 5'd0;
        end else begin
            if (load_codes) begin
                w_r  <= w_codes;
                x_r  <= x_codes;
                step <= 5'd0;
            end else begin
                step <= step + 5'd1;
            end
        end
    end

    reg [4:0] th_x, th_w;
    always @(*) begin
        case (step)
            5'd 0: th_x = 5'd21;
            5'd 1: th_x = 5'd5;
            5'd 2: th_x = 5'd29;
            5'd 3: th_x = 5'd13;
            5'd 4: th_x = 5'd17;
            5'd 5: th_x = 5'd1;
            5'd 6: th_x = 5'd25;
            5'd 7: th_x = 5'd9;
            5'd 8: th_x = 5'd23;
            5'd 9: th_x = 5'd7;
            5'd10: th_x = 5'd31;
            5'd11: th_x = 5'd15;
            5'd12: th_x = 5'd19;
            5'd13: th_x = 5'd3;
            5'd14: th_x = 5'd27;
            5'd15: th_x = 5'd11;
            5'd16: th_x = 5'd20;
            5'd17: th_x = 5'd4;
            5'd18: th_x = 5'd28;
            5'd19: th_x = 5'd12;
            5'd20: th_x = 5'd16;
            5'd21: th_x = 5'd0;
            5'd22: th_x = 5'd24;
            5'd23: th_x = 5'd8;
            5'd24: th_x = 5'd22;
            5'd25: th_x = 5'd6;
            5'd26: th_x = 5'd30;
            5'd27: th_x = 5'd14;
            5'd28: th_x = 5'd18;
            5'd29: th_x = 5'd2;
            5'd30: th_x = 5'd26;
            5'd31: th_x = 5'd10;
            default: th_x = 5'd0;
        endcase
        case (step)
            5'd 0: th_w = 5'd11;
            5'd 1: th_w = 5'd27;
            5'd 2: th_w = 5'd19;
            5'd 3: th_w = 5'd3;
            5'd 4: th_w = 5'd7;
            5'd 5: th_w = 5'd23;
            5'd 6: th_w = 5'd31;
            5'd 7: th_w = 5'd15;
            5'd 8: th_w = 5'd13;
            5'd 9: th_w = 5'd29;
            5'd10: th_w = 5'd21;
            5'd11: th_w = 5'd5;
            5'd12: th_w = 5'd1;
            5'd13: th_w = 5'd17;
            5'd14: th_w = 5'd25;
            5'd15: th_w = 5'd9;
            5'd16: th_w = 5'd8;
            5'd17: th_w = 5'd24;
            5'd18: th_w = 5'd16;
            5'd19: th_w = 5'd0;
            5'd20: th_w = 5'd4;
            5'd21: th_w = 5'd20;
            5'd22: th_w = 5'd28;
            5'd23: th_w = 5'd12;
            5'd24: th_w = 5'd14;
            5'd25: th_w = 5'd30;
            5'd26: th_w = 5'd22;
            5'd27: th_w = 5'd6;
            5'd28: th_w = 5'd2;
            5'd29: th_w = 5'd18;
            5'd30: th_w = 5'd26;
            5'd31: th_w = 5'd10;
            default: th_w = 5'd0;
        endcase
    end

    wire signed [1:0] bit_prod [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire       ws = w_r[g*6 + 5];
            wire [4:0] wm = w_r[g*6 +: 5];
            wire       xs = x_r[g*6 + 5];
            wire [4:0] xm = x_r[g*6 +: 5];
            wire       bw = (wm > th_w);
            wire       bx = (xm > th_x);
            wire       hit = bw & bx;
            wire       neg = ws ^ xs;
            assign bit_prod[g] = hit ? (neg ? -2'sd1 : 2'sd1) : 2'sd0;
        end
    endgenerate

    wire signed [4:0] cyc_sum =
        (bit_prod[0] + bit_prod[1]) + (bit_prod[2] + bit_prod[3]) +
        (bit_prod[4] + bit_prod[5]) + (bit_prod[6] + bit_prod[7]);

    always @(posedge clk) begin
        if (rst || acc_clear)
            acc_out <= 24'sd0;
        else
            acc_out <= acc_out + {{19{cyc_sum[4]}}, cyc_sum};
    end
endmodule
