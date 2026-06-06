import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from os.path import join
import onnx.numpy_helper as nph
import matplotlib.pyplot as plt

# build
import torchvision
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg

from qonnx.core.datatype import DataType
from brevitas.export import export_qonnx
from brevitas.nn import QuantConv2d, QuantReLU, QuantIdentity
from qonnx.transformation.base import Transformation

from qonnx.core.modelwrapper import ModelWrapper

from collections import OrderedDict

#verilator tests
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
import finn.core.onnx_exec as oxe
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames, GiveReadableTensorNames

import qonnx.custom_op.registry as registry
from finn.util.basic import get_rtlsim_trace_depth

IN_CH = 64
OUT_CH = 64
K_SIZE = 1
BITW = 32
OUT_DATA_DIR = "notebooks/pot_testbench/data"
OUT_MDL_DIR = "notebooks/pot_testbench/model"
LYR_CFG_DIR = "notebooks/pot_testbench/layer_cfg"

from brevitas.quant.scaled_int import Int8WeightPerTensorFloat
from brevitas.inject.enum import ScalingImplType, RestrictValueType
class Int4WeightPerTensorFloat(Int8WeightPerTensorFloat):
    bit_width = 4

class Sub_Weights(Transformation):
    """HACK - Substitute weights of a single CONV layer with pot quantized weights"""

    def __init__(self,weights_path):
        super().__init__()
        self.weights_path = weights_path
    
    def apply(self, model):
        w_torch = torch.load(self.weights_path)
        bitwidth = 4
        sf, w_q, exponents = powers_of_two_quantizer(w_torch, bitwidth)
        new_weights = exponents.to(torch.float32).numpy()
        mul_count = 0
        for n in model.graph.node:
            if n.op_type == "Conv":
                model.set_initializer(n.input[1], new_weights)
                # model.set_tensor_datatype(n.input[1], DataType[f"INT{bitwidth}"])
                model.set_tensor_datatype(n.input[1], DataType[f"UINT{bitwidth}"])
                # print('changed', n.input[1], 'int7')
            if n.op_type == "Mul":
                if mul_count == 0:
                    model.set_initializer(n.input[1], sf.numpy())
                else:
                    mul_count += 1
        return (model,False)
    

def step_pin_mvau_weights_int4(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    for node in model.graph.node:
        if node.op_type in ("MVAU_rtl", "MVAU_hls", "MVAU"):
            getCustomOp(node).set_nodeattr("weightDataType", "INT4")
            model.set_tensor_datatype(node.input[1], DataType["INT4"])
    return model


def powers_of_two_quantizer(weights, bitwidth=4):
    w_module = torch.absolute(weights)
    scaling_factor = torch.max(w_module)
    sign_mask = torch.where(weights > 0, torch.ones_like(weights), torch.ones_like(weights) * (-1))

    w_scaled = w_module / scaling_factor
    min_quantized_weight_value = 2 ** ((1 - 2 ** (bitwidth - 1)) + 1)
    w_pruned = torch.where(w_scaled < min_quantized_weight_value, torch.zeros_like(weights), w_scaled)

    zero_mask = torch.where(w_pruned == 0, torch.zeros_like(weights), torch.ones_like(weights))

    w_log = torch.log2(w_pruned)

    w_rounded = torch.ceil(w_log)
    w_quant = torch.clip(w_rounded, (1 - 2 ** (bitwidth - 1)) + 1, 1)  # correction to include 0 weight (and allow for safe pruning)
    mask = (sign_mask < 0).numpy().astype(np.int32)
    exponents = np.abs(w_quant) + mask * 2**(bitwidth - 1)
    zero_exponents = torch.where(w_rounded == float('-Inf'), (2 ** (bitwidth - 1) - 1) * torch.ones_like(exponents), exponents)
    quantized = (((2 ** w_quant)) * sign_mask) * zero_mask

    return scaling_factor, quantized, zero_exponents


def create_test_inputs():
    test_input = torch.randint(0, 256, (1, IN_CH, 16, 16)).float()
    np.save(join(OUT_DATA_DIR,'test_input.npy'), test_input.numpy().transpose(0, 2, 3, 1)) # save as NHWC

    w_float = torch.rand(OUT_CH, IN_CH, K_SIZE, K_SIZE)
    torch.save(w_float, join(OUT_DATA_DIR,"test_weights.pt"))

def test_powers_of_two_quantizer():
    # load test input
    test_input = np.load(join(OUT_DATA_DIR,'test_input.npy')).transpose(0,3,1,2)#-> convert back to NCHW
    test_input = torch.from_numpy(test_input).float()

    # load weights
    w_float = torch.load(join(OUT_DATA_DIR,"test_weights.pt")).float()
    print(f"w_float == {w_float}")
    print("--"*10)

    # quantize weights using powers of two quantizer
    sf, w_q, exponents = powers_of_two_quantizer(w_float, BITW)
    print(f"sf == {sf}")
    print(f"w_q == {w_q}")
    print(f"exponents == {exponents}")

    # test output
    conv = torch.nn.Conv2d(IN_CH, OUT_CH, K_SIZE, bias=False, stride=1, padding=1)
    conv.weight = torch.nn.Parameter(w_q)
    output_quant = conv(test_input) * sf
    np.save(join(OUT_DATA_DIR,'test_output.npy'), output_quant.detach().numpy())

    # create a quantized model (not using pot) and export to ONNX
    net = QuantConv2d(IN_CH, OUT_CH, K_SIZE, bias=False, stride=1, padding=1, weight_quant=Int4WeightPerTensorFloat) 
    net.weight = torch.nn.Parameter(w_q)
    print(f"Quantized output:\n {net(test_input)}")
    model = torch.nn.Sequential(
        OrderedDict(
            [   
                ("conv1", net)
            ]
        )
    )
    
    export_qonnx(model, test_input, join(OUT_MDL_DIR,'conv.onnx'))   


def step_replace_weights(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    weights_file = join(OUT_DATA_DIR,"test_weights.pt")
    model = model.transform(Sub_Weights(weights_file))
    return model


def step_change_input_type(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    global_inp_name = model.graph.input[0].name
    model.set_tensor_datatype(global_inp_name, DataType["UINT8"])
    return model


def step_unique_names(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    return model


def build_prehack():
    BUILD_DIR = os.environ["FINN_BUILD_DIR"]
    OUTPUT_DIR = join(BUILD_DIR,"pot_test")
    model_file = join(OUT_MDL_DIR,"conv.onnx")
    layer_file = join(LYR_CFG_DIR,"layers.json")
    folding_file = join(LYR_CFG_DIR,"folding_config.json")
    BOARD = "KV260_SOM"

    build_steps_prehack = [
        "step_qonnx_to_finn",
        step_change_input_type,
        step_replace_weights,
        "step_tidy_up",
        "step_streamline",
        "step_convert_to_hw",
        "step_specialize_layers",
        "step_apply_folding_config",
        "step_transpose_decomposition",
        step_unique_names,
        "step_create_dataflow_partition",
        "step_minimize_bit_width",
        # step_pin_mvau_weights_int4,
        "step_hw_codegen",
        "step_hw_ipgen",
    ]

    cfg = build.DataflowBuildConfig(
        output_dir=OUTPUT_DIR,
        verbose=True,
        standalone_thresholds=True,
        auto_fifo_depths=False,
        split_large_fifos=True,
        synth_clk_period_ns=5,
        specialize_layers_config_file=layer_file,
        folding_config_file=folding_file,
        board=BOARD,
        shell_flow_type=build_cfg.ShellFlowType.VIVADO_ZYNQ,
        steps=build_steps_prehack,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.BITFILE,
            build_cfg.DataflowOutputType.PYNQ_DRIVER,
            build_cfg.DataflowOutputType.DEPLOYMENT_PACKAGE,
        ],
    )
    build.build_dataflow_cfg(model_file, cfg)

from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles

def step_annotate_cycles(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    return model.transform(AnnotateCycles())


def build_posthack():
    BUILD_DIR = os.environ["FINN_BUILD_DIR"]
    OUTPUT_DIR = join(BUILD_DIR,"pot_test")
    model_file = join(OUTPUT_DIR,"intermediate_models","step_hw_ipgen.onnx")
    layer_file = join(LYR_CFG_DIR,"layers.json")
    BOARD = "KV260_SOM"

    build_steps_posthack = [
        "step_set_fifo_depths",
        step_annotate_cycles,
        "step_create_stitched_ip",
        "step_measure_rtlsim_performance",
        "step_synthesize_bitfile"
        # "step_make_pynq_driver",
        # "step_deployment_package",
    ]

    cfg = build.DataflowBuildConfig(
        output_dir=OUTPUT_DIR,
        verbose=True,
        standalone_thresholds=True,
        auto_fifo_depths=False,
        split_large_fifos=True,
        synth_clk_period_ns=5,
        specialize_layers_config_file=layer_file,
        board=BOARD,
        shell_flow_type=build_cfg.ShellFlowType.VIVADO_ZYNQ,
        steps=build_steps_posthack,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.OOC_SYNTH,
            build_cfg.DataflowOutputType.STITCHED_IP,
            build_cfg.DataflowOutputType.BITFILE,
            build_cfg.DataflowOutputType.PYNQ_DRIVER,
            build_cfg.DataflowOutputType.DEPLOYMENT_PACKAGE,
        ],
    )
    build.build_dataflow_cfg(model_file, cfg)

def hw_reference(inp_nchw, weights, bitwidth=4):          # inp: integer UINT8 acts, NCHW
    sf, w_q, exps = powers_of_two_quantizer(torch.as_tensor(weights), bitwidth)
    E = exps.numpy().astype(np.int64).reshape(weights.shape[0], weights.shape[1])
    half = 2**(bitwidth-1)
    sign  = np.where(E >= half, -1, 1)
    shift = E & (half - 1)
    zero  = (shift == half - 1)                            # all-ones exp = zero code
    a = np.rint(inp_nchw).astype(np.int64)
    out = np.zeros((a.shape[0], E.shape[0], a.shape[2], a.shape[3]), np.int64)
    for oc in range(E.shape[0]):
        for ic in range(E.shape[1]):
            if not zero[oc, ic]:
                out[:, oc] += sign[oc, ic] * (a[:, ic] >> shift[oc, ic])   # floor!
    return out, sf


def test_verilator():
    BUILD_DIR = os.environ["FINN_BUILD_DIR"]
    dirc = join(BUILD_DIR,"pot_test","intermediate_models")
    os.environ["RTLSIM_TRACE_DEPTH"] = "3"
    #Load test input
    test_input = np.load(join(OUT_DATA_DIR,'test_input.npy')).transpose(0,3,1,2)
    #Load test output
    # test_output = np.load(join(OUT_DATA_DIR,'test_output.npy'))
    test_output, sf = hw_reference(test_input, torch.load(join(OUT_DATA_DIR,"test_weights.pt")), 4)
    test_output = np.pad(test_output.astype(np.float32) * sf.numpy(), ((0,0),(0,0),(1,1),(1,1)))

    print(f"test_input.shape: {test_input.shape}")

    #Create dicitonary for onnx execution
    input_dict = {"global_in": test_input.astype(np.float32)}

    #Load child model and prepare for rtlsim
    child_model = ModelWrapper(join(dirc,"step_hw_ipgen.onnx"))
    child_model = child_model.transform(SetExecMode("rtlsim"))
    child_model = child_model.transform(PrepareRTLSim())
    child_model.save(join(dirc,"step_hw_ipgen_dataflow_child.onnx"))

    # parent model
    model_for_rtlsim = ModelWrapper(join(dirc,"dataflow_parent.onnx"))
    # reference child model
    sdp_node = getCustomOp(model_for_rtlsim.graph.node[1])
    sdp_node.set_nodeattr("model", join(dirc,"step_hw_ipgen_dataflow_child.onnx"))
    model_for_rtlsim = model_for_rtlsim.transform(SetExecMode("rtlsim"))
    
    # Execute the model using the onnx executor, which will run the RTL simulation for the child model and return the outputs
    output_dict = oxe.execute_onnx(model_for_rtlsim, input_dict, True)
    print("Output from onnx executor (after RTL simulation):")
    print(output_dict["global_out"])
    print("Expected output (test_output):")
    print(test_output)

    print(f"Keys in output dictionary: {list(output_dict.keys())}")
    print(f"Output shape: {output_dict['global_out'].shape}")
    print(f"Test output shape: {test_output.shape}")
    print(f"Error between simulated output and expected output: {np.linalg.norm(output_dict['global_out'] - test_output)}")


if __name__ == "__main__":
    ## FIRST, run the test to generate the ONNX model and test data
    ## dont forget to set BEHAVIORAL, in the generated MVAU_rtl wrapper
    build_prehack()
    ## THEN, run the build_posthack to generate the RTL simulation model and run the simulation
    build_posthack()
    test_verilator()

    ## Misc Tests
    # create_test_inputs()
    # test_powers_of_two_quantizer()

