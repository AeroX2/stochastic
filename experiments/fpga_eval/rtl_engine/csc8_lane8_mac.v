// Fixed-Width CSC-8b Event-Driven Spiking Decoder + MAC Front-End (8 tuples/cycle = 64 bits/cycle)
// ZERO barrel shifters! ZERO variable-length stalls!
// Each byte = {skip[3:0], w_signed[3:0]}:
//   - w_signed == 0 : pure +16 row-skip escape (no MAC)
//   - w_signed != 0 : row += skip; acc[row] += x_spike * w_signed; row += 1
// Instantiating 4 units/HBM-channel x 32 channels consumes 256 bits/cyc/ch = 100% HBM2/HBM2e line rate!
module csc8_lane8_mac (
    input  wire        clk,
    input  wire        rst,
    input  wire        col_start,
    input  wire        in_valid,
    input  wire [63:0] in_bytes,     // 8 fixed-width CSC-8b tuples straight from HBM2/HBM2e!
    input  wire signed [7:0] x_spike,// active non-zero spike value
    output reg         out_valid,
    output reg  [7:0]  out_en,       // 1 if tuple is non-zero weight (0 if pure-skip escape)
    output reg  [87:0] out_rows,     // 8 x 11-bit exact target output row indices (0..2047, no wrap!)
    output reg  [95:0] out_prods     // 8 x signed 12-bit (x_spike * w_signed)
);
    reg [63:0] bytes_r;
    reg signed [7:0] x_r;
    reg valid_r;
    reg [10:0] base_row;

    wire [3:0] sk [0:7];
    wire signed [3:0] wv [0:7];
    wire       is_nz [0:7];
    wire [4:0] adv [0:7];
    wire [10:0] row_pos [0:7];
    wire [10:0] row_after [0:7];
    wire signed [11:0] prod [0:7];

    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : tup
            assign sk[g]    = bytes_r[g*8 + 4 +: 4];
            assign wv[g]    = bytes_r[g*8 +: 4];
            assign is_nz[g] = (wv[g] != 4'sd0);
            // If non-zero: target row = prev + sk, next base = prev + sk + 1
            // If pure-skip (w==0): next base = prev + 16
            assign adv[g]   = is_nz[g] ? ({1'b0, sk[g]} + 5'd1) : 5'd16;
            assign prod[g]  = x_r * wv[g];
        end
    endgenerate

    // 8-element parallel prefix sum of row offsets (tiny 11-bit carry tree, 0 barrel shifters!)
    assign row_pos[0]   = base_row + {7'd0, sk[0]};
    assign row_after[0] = base_row + {6'd0, adv[0]};
    assign row_pos[1]   = row_after[0] + {7'd0, sk[1]};
    assign row_after[1] = row_after[0] + {6'd0, adv[1]};
    assign row_pos[2]   = row_after[1] + {7'd0, sk[2]};
    assign row_after[2] = row_after[1] + {6'd0, adv[2]};
    assign row_pos[3]   = row_after[2] + {7'd0, sk[3]};
    assign row_after[3] = row_after[2] + {6'd0, adv[3]};
    assign row_pos[4]   = row_after[3] + {7'd0, sk[4]};
    assign row_after[4] = row_after[3] + {6'd0, adv[4]};
    assign row_pos[5]   = row_after[4] + {7'd0, sk[5]};
    assign row_after[5] = row_after[4] + {6'd0, adv[5]};
    assign row_pos[6]   = row_after[5] + {7'd0, sk[6]};
    assign row_after[6] = row_after[5] + {6'd0, adv[6]};
    assign row_pos[7]   = row_after[6] + {7'd0, sk[7]};
    assign row_after[7] = row_after[6] + {6'd0, adv[7]};

    always @(posedge clk) begin
        if (rst) begin
            bytes_r <= 64'd0; x_r <= 8'sd0; valid_r <= 1'b0; base_row <= 11'd0;
            out_valid <= 1'b0; out_en <= 8'd0; out_rows <= 88'd0; out_prods <= 96'd0;
        end else begin
            bytes_r <= in_bytes;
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
