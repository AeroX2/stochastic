// Fixed-Width CSC-6b Event-Driven Spiking Decoder + MAC Front-End (8 tuples/cycle = 48 bits/cycle)
// Each 6-bit tuple = {skip[2:0], w_signed[2:0]}:
//   - w_signed == 0 : pure +8 row-skip escape (no MAC)
//   - w_signed != 0 : row += skip; acc[row] += x_spike * w_signed; row += 1 (w in [-3..+3])
// ZERO barrel shifters! ZERO variable-length stalls!
// 100% HBM2 (U280, 360 GB/s = 11,520 b/cyc): needs 240 units -> ~100% line-rate saturation!
module csc6_lane8_mac (
    input  wire        clk,
    input  wire        rst,
    input  wire        col_start,
    input  wire        in_valid,
    input  wire [47:0] in_tuples,    // 8 x 6-bit CSC-6b tuples straight from HBM!
    input  wire signed [7:0] x_spike,
    output reg         out_valid,
    output reg  [7:0]  out_en,
    output reg  [87:0] out_rows,     // 8 x 11-bit exact target output row indices
    output reg  [87:0] out_prods     // 8 x signed 11-bit (x_spike[7:0] * w[2:0])
);
    reg [47:0] tup_r;
    reg signed [7:0] x_r;
    reg valid_r;
    reg [10:0] base_row;

    wire [2:0] sk [0:7];
    wire signed [2:0] wv [0:7];
    wire       is_nz [0:7];
    wire [3:0] adv [0:7];
    wire [10:0] row_pos [0:7];
    wire [10:0] row_after [0:7];
    wire signed [10:0] prod [0:7];

    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : tup
            assign sk[g]    = tup_r[g*6 + 3 +: 3];
            assign wv[g]    = tup_r[g*6 +: 3];
            assign is_nz[g] = (wv[g] != 3'sd0);
            assign adv[g]   = is_nz[g] ? ({1'b0, sk[g]} + 4'd1) : 4'd8;
            // W3 signed multiply (w in {-3,-2,-1,0,+1,+2,+3}): literally 1 shift-add in LUTs!
            assign prod[g]  = x_r * wv[g];
        end
    endgenerate

    assign row_pos[0]   = base_row + {8'd0, sk[0]};
    assign row_after[0] = base_row + {7'd0, adv[0]};
    assign row_pos[1]   = row_after[0] + {8'd0, sk[1]};
    assign row_after[1] = row_after[0] + {7'd0, adv[1]};
    assign row_pos[2]   = row_after[1] + {8'd0, sk[2]};
    assign row_after[2] = row_after[1] + {7'd0, adv[2]};
    assign row_pos[3]   = row_after[2] + {8'd0, sk[3]};
    assign row_after[3] = row_after[2] + {7'd0, adv[3]};
    assign row_pos[4]   = row_after[3] + {8'd0, sk[4]};
    assign row_after[4] = row_after[3] + {7'd0, adv[4]};
    assign row_pos[5]   = row_after[4] + {8'd0, sk[5]};
    assign row_after[5] = row_after[4] + {7'd0, adv[5]};
    assign row_pos[6]   = row_after[5] + {8'd0, sk[6]};
    assign row_after[6] = row_after[5] + {7'd0, adv[6]};
    assign row_pos[7]   = row_after[6] + {8'd0, sk[7]};
    assign row_after[7] = row_after[6] + {7'd0, adv[7]};

    always @(posedge clk) begin
        if (rst) begin
            tup_r <= 48'd0; x_r <= 8'sd0; valid_r <= 1'b0; base_row <= 11'd0;
            out_valid <= 1'b0; out_en <= 8'd0; out_rows <= 88'd0; out_prods <= 88'd0;
        end else begin
            tup_r   <= in_tuples;
            x_r     <= x_spike;
            valid_r <= in_valid;
            if (col_start)
                base_row <= 11'd0;
            else if (valid_r)
                base_row <= row_after[7];

            out_valid <= valid_r;
            out_en    <= {is_nz[7], is_nz[6], is_nz[5], is_nz[4], is_nz[3], is_nz[2], is_nz[1], is_nz[0]};
            out_rows  <= {row_pos[7], row_pos[6], row_pos[5], row_pos[4], row_pos[3], row_pos[2], row_pos[1], row_pos[0]};
            out_prods <= {prod[7], prod[6], prod[5], prod[4], prod[3], prod[2], prod[1], prod[0]};
        end
    end
endmodule
