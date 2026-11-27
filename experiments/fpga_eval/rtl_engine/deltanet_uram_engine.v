// On-Chip URAM Gated DeltaNet State Update Engine (8 parallel fixed-point Q1.15 lanes/cycle)
// For Qwen3.8-27B's 48 linear_attention layers:
//   S_new[i] = (alpha * S_old[i] + k_i * delta_j) >>> 15
//   o_acc   += (S_new[i] * q_i) >>> 15
// Instantiating 16 of these engines (128 lanes/cycle @ 250 MHz = 32 G state-updates/s) updates
// a full 524k-element Qwen3.8 DeltaNet layer state in 16.4 us with ZERO HBM reads/writes!
module deltanet_uram_engine (
    input  wire         clk,
    input  wire         rst,
    input  wire         acc_clear,
    input  wire signed [15:0] alpha_decay, // Q1.15 decay gate in [0, 1)
    input  wire signed [15:0] delta_val,   // Q1.15 beta * (v_j - v_pred_j)
    input  wire [127:0] s_old_vec,         // 8 x Q1.15 state entries read from URAM
    input  wire [127:0] k_vec,             // 8 x Q1.15 key vector slice
    input  wire [127:0] q_vec,             // 8 x Q1.15 query vector slice
    output reg  [127:0] s_new_vec,         // 8 x Q1.15 updated state written back to URAM
    output reg  signed [31:0] o_acc        // accumulated output component for head value j
);
    reg signed [15:0] alpha_r, delta_r;
    reg [127:0] s_r, k_r, q_r;
    always @(posedge clk) begin
        if (rst) begin
            alpha_r <= 16'sd0; delta_r <= 16'sd0;
            s_r <= 128'd0; k_r <= 128'd0; q_r <= 128'd0;
        end else begin
            alpha_r <= alpha_decay; delta_r <= delta_val;
            s_r <= s_old_vec; k_r <= k_vec; q_r <= q_vec;
        end
    end

    wire signed [15:0] s_upd [0:7];
    wire signed [23:0] q_prod [0:7];

    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : lane
            wire signed [15:0] so = s_r[g*16 +: 16];
            wire signed [15:0] kv = k_r[g*16 +: 16];
            wire signed [15:0] qv = q_r[g*16 +: 16];
            wire signed [31:0] decayed = alpha_r * so;
            wire signed [31:0] update  = kv * delta_r;
            wire signed [32:0] sum33   = decayed + update;
            assign s_upd[g] = sum33[30:15];
            wire signed [31:0] qp = s_upd[g] * qv;
            assign q_prod[g] = qp[31:8];
        end
    endgenerate

    wire signed [26:0] q_sum =
        (q_prod[0] + q_prod[1]) + (q_prod[2] + q_prod[3]) +
        (q_prod[4] + q_prod[5]) + (q_prod[6] + q_prod[7]);

    always @(posedge clk) begin
        if (rst) begin
            s_new_vec <= 128'd0;
            o_acc     <= 32'sd0;
        end else begin
            s_new_vec <= {s_upd[7], s_upd[6], s_upd[5], s_upd[4], s_upd[3], s_upd[2], s_upd[1], s_upd[0]};
            if (acc_clear)
                o_acc <= 32'sd0;
            else
                o_acc <= o_acc + {{5{q_sum[26]}}, q_sum};
        end
    end
endmodule
