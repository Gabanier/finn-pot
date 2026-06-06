/******************************************************************************
 * @brief   MVU compute kernel for power-of-two  weights.
 *
 * @details
 *  Weight encoding:
 *    w[WEIGHT_WIDTH-1]       : sign  (0 = add partial product, 1 = subtract)
 *    w[WEIGHT_WIDTH-2 : 0]  : exponent for right-shift 
 *
 *  Zero-weight encoding:
 *    exp == '1  is reserved as the zero-weight code.
 *****************************************************************************/

module mvu_bitshift #(
    int unsigned  PE,
    int unsigned  SIMD,
    int unsigned  WEIGHT_WIDTH,       // must be >= 2:  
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

    //constants
    localparam int unsigned  EXP_BITS   = WEIGHT_WIDTH - 1;

    localparam int unsigned  PP_WIDTH   = ACTIVATION_WIDTH + 1;

    localparam int unsigned  TREE_DEPTH = $clog2(SIMD);
    localparam int unsigned  PIPE_DEPTH = TREE_DEPTH + 4;

    localparam longint signed  PP_LO = -(longint'(1) << (PP_WIDTH-1));
    localparam longint signed  PP_HI =  (longint'(1) << (PP_WIDTH-1)) - 1;
    localparam int unsigned    SUM_W = sumwidth(SIMD, PP_WIDTH, PP_LO, PP_HI);


/* verilator lint_off LITENDIAN */
    logic [1:PIPE_DEPTH]  L = '0;
/* verilator lint_on LITENDIAN */
    always_ff @(posedge clk) begin
        if (rst)     L <= '0;
        else if (en) L <= {last, L[1:PIPE_DEPTH-1]};
    end
    assign vld = L[PIPE_DEPTH];
    uwire  acc_rst = L[PIPE_DEPTH-1];

    logic [SIMD-1:0][ACTIVATION_WIDTH-1:0]  A1    = '0;
    logic                                   Zero1 = '0;
    always_ff @(posedge clk) begin
        if (rst) begin
            A1    <= '0;
            Zero1 <= '0;
        end else if (en) begin
            A1    <= a;
            Zero1 <= zero;
        end
    end

    for (genvar c = 0; c < PE; c++) begin : genPipes
        uwire signed [PP_WIDTH-1:0]  pp[SIMD];

        for (genvar s = 0; s < SIMD; s++) begin : genSIMD

            logic [EXP_BITS-1:0]  E1 = '0;   // right-shift exponent
            logic                 S1 = '0;   // sign

            always_ff @(posedge clk) begin
                if (rst) begin
                    E1 <= '0;  S1 <= '0;
                end else if (en) begin
                    S1 <= w[c][s][WEIGHT_WIDTH-1];
                    E1 <= w[c][s][EXP_BITS-1:0];
                end
            end

            uwire  Z1 = Zero1 || (&E1);
            logic signed [PP_WIDTH-1:0]  PP2 = '0;

            always_ff @(posedge clk) begin
                if (rst) begin
                    PP2 <= '0;
                end else if (en) begin
                    automatic logic signed [PP_WIDTH-1:0]  shifted;

                    if (Z1) begin
                        shifted = '0;
                    end else if (SIGNED_ACTIVATIONS) begin
                        shifted = $signed(A1[s]) >>> E1;
                    end else begin
                        shifted = $signed({1'b0, A1[s]}) >> E1;
                    end

                    PP2 <= S1 ? -shifted : shifted;
                end
            end

            assign pp[s] = PP2;

        end : genSIMD

        uwire [PP_WIDTH-1:0]  arg[SIMD];
        for (genvar s = 0; s < SIMD; s++)  assign arg[s] = pp[s];

        uwire [SUM_W-1:0]  fold_sum;
        add_multi #(
            .N         (SIMD),
            .DEPTH     (TREE_DEPTH),
            .ARG_WIDTH (PP_WIDTH),
            .ARG_LO    (PP_LO),
            .ARG_HI    (PP_HI)
        ) reduce (
            .clk, .rst, .en,
            .arg (arg),
            .sum (fold_sum)
        );

        logic signed [ACCU_WIDTH-1:0]  Acc = '0;

        always_ff @(posedge clk) begin
            if (rst)          Acc <= '0;
            else if (en) begin

                if (acc_rst)  Acc <= $signed(fold_sum);
                else          Acc <= $signed(Acc) + $signed(fold_sum);
            end
        end

        logic signed [ACCU_WIDTH-1:0]  Res5 = 'x;

        always_ff @(posedge clk) begin
            if (rst)     Res5 <= 'x;
            else if (en) Res5 <= Acc;
        end

        assign p[c] = Res5;

    end : genPipes

endmodule : mvu_bitshift