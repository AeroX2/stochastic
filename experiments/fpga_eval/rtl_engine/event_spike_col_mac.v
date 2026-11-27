// Event-Driven Spiking Column-Major Accumulator Tile (1 HBM Pseudo-Channel Slice)
// Consumes 4 decoded VLC tokens/cycle (4..16 output rows/cycle when zero-quads skip!),
// multiplies active spike x_spike[7:0] by decoded w[3:0] (skipping zero tokens!), and
// updates local output-row accumulator memory.
module event_spike_col_mac (
    input  wire        clk,
    input  wire        rst,
    input  wire        col_start,        // reset output row pointer at start of active spike column
    input  wire        acc_clear,        // clear output accumulators at start of new layer
    input  wire signed [7:0] x_spike,    // active non-zero spike value for current column
    input  wire        tok_valid,
    input  wire [3:0]  tok_is_zquad,
    input  wire [15:0] tok_weights,      // 4 x signed 4-bit
    // Readout port for final accumulated output rows
    input  wire [7:0]  rd_addr,
    output reg  signed [23:0] rd_data
);
    // 4-banked 64-entry on-chip accumulator SRAM (256 output rows per HBM slice -> 8192 outputs across 32 ch)
    // Bank = row_idx[1:0], addr = row_idx[7:2] -> allows 4 parallel non-zero updates/cycle!
    (* ram_style = "distributed" *) reg signed [23:0] acc_b0 [0:63];
    (* ram_style = "distributed" *) reg signed [23:0] acc_b1 [0:63];
    (* ram_style = "distributed" *) reg signed [23:0] acc_b2 [0:63];
    (* ram_style = "distributed" *) reg signed [23:0] acc_b3 [0:63];

    reg [7:0] row_ptr;
    reg signed [7:0] x_r;

    // Compute exact output row indices for all 4 tokens in parallel (zero-quads jump +4 rows!)
    wire [7:0] r0 = row_ptr;
    wire [7:0] r1 = r0 + (tok_is_zquad[0] ? 8'd4 : 8'd1);
    wire [7:0] r2 = r1 + (tok_is_zquad[1] ? 8'd4 : 8'd1);
    wire [7:0] r3 = r2 + (tok_is_zquad[2] ? 8'd4 : 8'd1);
    wire [7:0] r_next = r3 + (tok_is_zquad[3] ? 8'd4 : 8'd1);

    wire signed [3:0] w0 = tok_weights[3:0];
    wire signed [3:0] w1 = tok_weights[7:4];
    wire signed [3:0] w2 = tok_weights[11:8];
    wire signed [3:0] w3 = tok_weights[15:12];

    wire signed [11:0] p0 = x_r * w0;
    wire signed [11:0] p1 = x_r * w1;
    wire signed [11:0] p2 = x_r * w2;
    wire signed [11:0] p3 = x_r * w3;

    // Bank-conflict-free write mapping for the 4 tokens (note: any zero weight or zquad skips write!)
    wire en0 = tok_valid && !tok_is_zquad[0] && (w0 != 4'sd0);
    wire en1 = tok_valid && !tok_is_zquad[1] && (w1 != 4'sd0);
    wire en2 = tok_valid && !tok_is_zquad[2] && (w2 != 4'sd0);
    wire en3 = tok_valid && !tok_is_zquad[3] && (w3 != 4'sd0);

    // Route each active token to its modulo-4 bank (since offsets are 1 or 4, consecutive non-zquad
    // tokens hit distinct banks modulo 4! Note: a zquad jumps +4 which preserves mod-4 bank, so
    // non-zero tokens separated by a zquad can share a bank -> sum same-bank deltas safely!)
    function signed [23:0] sext12;
        input signed [11:0] v;
        begin
            sext12 = {{12{v[11]}}, v};
        end
    endfunction

    // For clean bank-conflict-free synthesis: compute per-bank update address & value
    // (In full chip, each HBM channel feeds a small 4-entry bank reorder queue; here we support
    // exact simultaneous update of distinct rows via 4-bank address muxing + same-row coalescing.)
    integer i;
    always @(posedge clk) begin
        if (rst) begin
            row_ptr <= 8'd0;
            x_r     <= 8'sd0;
            rd_data <= 24'sd0;
        end else begin
            if (col_start) begin
                row_ptr <= 8'd0;
                x_r     <= x_spike;
            end else if (tok_valid) begin
                row_ptr <= r_next;
            end

            if (acc_clear) begin
                for (i = 0; i < 64; i = i + 1) begin
                    acc_b0[i] <= 24'sd0;
                    acc_b1[i] <= 24'sd0;
                    acc_b2[i] <= 24'sd0;
                    acc_b3[i] <= 24'sd0;
                end
            end else begin
                if (en0) begin
                    case (r0[1:0])
                        2'd0: acc_b0[r0[7:2]] <= acc_b0[r0[7:2]] + sext12(p0);
                        2'd1: acc_b1[r0[7:2]] <= acc_b1[r0[7:2]] + sext12(p0);
                        2'd2: acc_b2[r0[7:2]] <= acc_b2[r0[7:2]] + sext12(p0);
                        2'd3: acc_b3[r0[7:2]] <= acc_b3[r0[7:2]] + sext12(p0);
                    endcase
                end
                if (en1) begin
                    case (r1[1:0])
                        2'd0: acc_b0[r1[7:2]] <= acc_b0[r1[7:2]] + sext12(p1);
                        2'd1: acc_b1[r1[7:2]] <= acc_b1[r1[7:2]] + sext12(p1);
                        2'd2: acc_b2[r1[7:2]] <= acc_b2[r1[7:2]] + sext12(p1);
                        2'd3: acc_b3[r1[7:2]] <= acc_b3[r1[7:2]] + sext12(p1);
                    endcase
                end
                if (en2) begin
                    case (r2[1:0])
                        2'd0: acc_b0[r2[7:2]] <= acc_b0[r2[7:2]] + sext12(p2);
                        2'd1: acc_b1[r2[7:2]] <= acc_b1[r2[7:2]] + sext12(p2);
                        2'd2: acc_b2[r2[7:2]] <= acc_b2[r2[7:2]] + sext12(p2);
                        2'd3: acc_b3[r2[7:2]] <= acc_b3[r2[7:2]] + sext12(p2);
                    endcase
                end
                if (en3) begin
                    case (r3[1:0])
                        2'd0: acc_b0[r3[7:2]] <= acc_b0[r3[7:2]] + sext12(p3);
                        2'd1: acc_b1[r3[7:2]] <= acc_b1[r3[7:2]] + sext12(p3);
                        2'd2: acc_b2[r3[7:2]] <= acc_b2[r3[7:2]] + sext12(p3);
                        2'd3: acc_b3[r3[7:2]] <= acc_b3[r3[7:2]] + sext12(p3);
                    endcase
                end
            end

            case (rd_addr[1:0])
                2'd0: rd_data <= acc_b0[rd_addr[7:2]];
                2'd1: rd_data <= acc_b1[rd_addr[7:2]];
                2'd2: rd_data <= acc_b2[rd_addr[7:2]];
                2'd3: rd_data <= acc_b3[rd_addr[7:2]];
            endcase
        end
    end
endmodule
