/******************************************************************************
 * @brief   MVU compute kernel for power-of-two weights.
 *
 * @details
 *  Weight encoding ):
 *    w[WEIGHT_WIDTH-1]       : sign  (0 = add, 1 = subtract)
 *    w[WEIGHT_WIDTH-2 : 0]  : exponent for right-shift 
 *
 *  Zero-weight encoding:
 *    exp == '1  is reserved as the zero-weight code.
 *****************************************************************************/
 
module mvu_bitshift #(
    int unsigned  PE,
    int unsigned  SIMD,
    int unsigned  WEIGHT_WIDTH,       // must be >= 2:  sign[1] + exp[WEIGHT_WIDTH-1]
    int unsigned  ACTIVATION_WIDTH,   // must be >= 2
    int unsigned  ACCU_WIDTH,
 
    bit  SIGNED_ACTIVATIONS = 0
)(
    input  logic  clk,
    input  logic  rst,
    input  logic  en,
 
    input  logic  last,
    input  logic  zero,   
 
    input  logic [PE  -1:0][SIMD-1:0][WEIGHT_WIDTH    -1:0]  w,
    input  logic            [SIMD-1:0][ACTIVATION_WIDTH-1:0]  a,
 
    output logic  vld,
    output logic signed [PE-1:0][ACCU_WIDTH-1:0]  p
);
 
    import mvu_pkg::*;
 
    // Parameter validation
    initial begin
        if (WEIGHT_WIDTH < 2) begin
            $error("%m: WEIGHT_WIDTH=%0d must be >= 2 (1 sign bit + 1 exponent bit).",
                   WEIGHT_WIDTH);
            $finish;
        end
        if (ACTIVATION_WIDTH < 2) begin
            $error("%m: ACTIVATION_WIDTH=%0d must be >= 2.", ACTIVATION_WIDTH);
            $finish;
        end
    end
 
    // Constants
    localparam int unsigned  EXP_BITS   = WEIGHT_WIDTH - 1;
 
    // Signed partial product per (PE,SIMD) pair after shift+sign.
    localparam int unsigned  PP_WIDTH   = ACTIVATION_WIDTH + 1;
    // Total pipeline depth 
    localparam int unsigned  PIPE_DEPTH = 3 + $clog2(SIMD) + (SIMD == 1) + 1;
 
/* verilator lint_off LITENDIAN */
    logic [1:PIPE_DEPTH]  L = '0;
/* verilator lint_on LITENDIAN */
    always_ff @(posedge clk) begin
        if (rst)     L <= '0;
        else if (en) L <= {last, L[1:PIPE_DEPTH-1]};
    end
    assign vld = L[PIPE_DEPTH];
 

    for (genvar c = 0; c < PE; c++) begin : genPipes
 
        // Per-SIMD accumulated partial sums fed into the SIMD reduction tree.
        uwire signed [ACCU_WIDTH-1:0]  p3[SIMD];
 
        for (genvar s = 0; s < SIMD; s++) begin : genSIMD
 
            logic [ACTIVATION_WIDTH-1:0]  A1 = '0;
            logic [EXP_BITS-1:0]          E1 = '0;   // right-shift exponent
            logic                         S1 = '0;   // sign: 
            logic                         Z1 = '0;   // zero flag (module or weight)
 
            always_ff @(posedge clk) begin
                if (rst) begin
                    A1 <= '0;  E1 <= '0;  S1 <= '0;  Z1 <= '0;
                end else if (en) begin
                    A1 <= a[s];
                    S1 <= w[c][s][WEIGHT_WIDTH-1];
                    E1 <= w[c][s][EXP_BITS-1:0];
                    Z1 <= zero || (&w[c][s][EXP_BITS-1:0]);
                end
            end
 
            logic signed [PP_WIDTH-1:0]  M2 = '0;
 
            always_ff @(posedge clk) begin
                if (rst) begin
                    M2 <= '0;
                end else if (en) begin
                    automatic logic [ACTIVATION_WIDTH-1:0]  shifted;
 
                    if (Z1) begin
                        shifted = '0;
                    end else if (SIGNED_ACTIVATIONS) begin
                        shifted = $unsigned($signed(A1) >>> E1);
                    end else begin
                        shifted = A1 >> E1;
                    end
 
                    M2 <= S1 ? -$signed({1'b0, shifted})
                             :  $signed({1'b0, shifted});
                end
            end
 

            logic signed [ACCU_WIDTH-1:0]  P3 = '0;
 
            always_ff @(posedge clk) begin
                if (rst)     P3 <= '0;
                else if (en) P3 <= $signed(M2) + (L[3] ? '0 : P3);
            end
 
            assign p3[s] = P3;
 
        end : genSIMD
 

        localparam longint signed  ARG_LO = -(longint'(1) << (ACCU_WIDTH-1));
        localparam longint signed  ARG_HI =  (longint'(1) << (ACCU_WIDTH-1)) - 1;
        localparam int unsigned    SUM_W  =  sumwidth(SIMD, ACCU_WIDTH, ARG_LO, ARG_HI);
 
        uwire [ACCU_WIDTH-1:0]  arg[SIMD];
        for (genvar s = 0; s < SIMD; s++) assign arg[s] = p3[s];
 
        uwire [SUM_W-1:0]  simd_sum;
        add_multi #(
            .N         (SIMD),
            .DEPTH     (PIPE_DEPTH - 4),
            .ARG_WIDTH (ACCU_WIDTH),
            .ARG_LO    (ARG_LO),
            .ARG_HI    (ARG_HI)
        ) reduce (
            .clk, .rst, .en,
            .arg (arg),
            .sum (simd_sum)
        );
 

        logic signed [ACCU_WIDTH-1:0]  Res5 = 'x;
 
        always_ff @(posedge clk) begin
            if (rst)     Res5 <= 'x;
            else if (en) Res5 <= simd_sum[ACCU_WIDTH-1:0];
        end
 
        assign p[c] = Res5;
 
    end : genPipes
 
endmodule : mvu_bitshift