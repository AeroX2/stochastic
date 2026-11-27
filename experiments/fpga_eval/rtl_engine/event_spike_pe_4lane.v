// Synthesis-Optimized 4-Lane Event-Driven Spiking Column-Major MAC PE (1 HBM Channel)
// Uses 4 independent 64-entry LUTRAM banks with 1 RMW port per bank (no multi-port bloat!).
// Pair with a tiny 8-entry skid buffer on VLC output -> sustains 4 non-zero MACs/cycle
// (equivalent to 8..16 raw weights/cycle at 50-75% weight sparsity!).
module event_spike_pe_4lane (
    input  wire        clk,
    input  wire        rst,
    input  wire        acc_clear,
    input  wire signed [7:0] x_spike,
    input  wire [3:0]  lane_en,
    input  wire [23:0] lane_addr,   // 4 x 6-bit bank row address
    input  wire [15:0] lane_w,      // 4 x signed 4-bit decoded non-zero weights
    input  wire [5:0]  rd_addr,
    output reg  [95:0] rd_data      // 4 x 24-bit accumulated outputs
);
    reg signed [7:0] x_r;
    reg [3:0]        en_r;
    reg [23:0]       addr_r;
    reg [15:0]       w_r;

    always @(posedge clk) begin
        if (rst) begin
            x_r <= 8'sd0; en_r <= 4'd0; addr_r <= 24'd0; w_r <= 16'd0;
        end else begin
            x_r <= x_spike; en_r <= lane_en; addr_r <= lane_addr; w_r <= lane_w;
        end
    end

    genvar b;
    generate
        for (b = 0; b < 4; b = b + 1) begin : bank
            (* ram_style = "distributed" *) reg signed [23:0] mem [0:63];
            wire [5:0] a = addr_r[b*6 +: 6];
            wire signed [3:0] wv = w_r[b*4 +: 4];
            wire signed [11:0] prod = x_r * wv;
            wire signed [23:0] cur  = mem[a];
            wire signed [23:0] nxt  = acc_clear ? 24'sd0 : (cur + {{12{prod[11]}}, prod});
            always @(posedge clk) begin
                if (en_r[b] || acc_clear)
                    mem[a] <= nxt;
                rd_data[b*24 +: 24] <= mem[rd_addr];
            end
        end
    endgenerate
endmodule
