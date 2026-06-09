import os
import argparse
import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
)


class RandomTokenCalibrationDataReader(CalibrationDataReader):
    def __init__(
        self,
        input_names,
        batch_size,
        seq_len,
        vocab_size,
        num_batches,
        token_low=0,
        token_high=10000,
        seed=1234,
    ):
        self.input_names = input_names
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_batches = num_batches
        self.token_low = token_low
        self.token_high = min(token_high, vocab_size)
        self.rng = np.random.default_rng(seed)
        self.count = 0

    def get_next(self):
        if self.count >= self.num_batches:
            return None

        self.count += 1
        feeds = {}

        for name in self.input_names:
            lname = name.lower()

            if "input_ids" in lname:
                feeds[name] = self.rng.integers(
                    low=self.token_low,
                    high=self.token_high,
                    size=(self.batch_size, self.seq_len),
                    dtype=np.int64,
                )
            elif "attention_mask" in lname:
                feeds[name] = np.ones(
                    (self.batch_size, self.seq_len),
                    dtype=np.int64,
                )
            else:
                feeds[name] = np.ones(
                    (self.batch_size, self.seq_len),
                    dtype=np.int64,
                )

        return feeds


def fix_input_shapes(model, batch_size, seq_len):
    for inp in model.graph.input:
        if inp.name in ["input_ids", "attention_mask"]:
            dims = inp.type.tensor_type.shape.dim
            if len(dims) >= 2:
                dims[0].dim_param = ""
                dims[0].dim_value = batch_size
                dims[1].dim_param = ""
                dims[1].dim_value = seq_len


def run_shape_inference(input_model_path, output_model_path, batch_size, seq_len):
    model = onnx.load(input_model_path)
    fix_input_shapes(model, batch_size, seq_len)

    fixed_tmp = output_model_path + ".fixed_tmp.onnx"
    onnx.save(model, fixed_tmp)

    try:
        from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

        print("[shape] Running ORT symbolic shape inference...")
        inferred = SymbolicShapeInference.infer_shapes(
            model,
            int_max=2**31 - 1,
            auto_merge=True,
            guess_output_rank=True,
            verbose=0,
        )
        fix_input_shapes(inferred, batch_size, seq_len)
        onnx.save(inferred, output_model_path)

    except Exception as e:
        print("[shape] ORT symbolic shape inference failed:", repr(e))
        print("[shape] Falling back to onnx.shape_inference.infer_shapes_path...")
        onnx.shape_inference.infer_shapes_path(fixed_tmp, output_model_path)

    try:
        os.remove(fixed_tmp)
    except OSError:
        pass


def count_qdq_zero_points(model_path):
    model = onnx.load(model_path)
    init_map = {
        init.name: onnx.numpy_helper.to_array(init)
        for init in model.graph.initializer
    }

    total = 0
    nonzero = 0

    for node in model.graph.node:
        if node.op_type in ["QuantizeLinear", "DequantizeLinear"] and len(node.input) >= 3:
            zp_name = node.input[2]
            if zp_name in init_map:
                total += 1
                zp = init_map[zp_name]
                if np.any(zp != 0):
                    nonzero += 1

    return total, nonzero


def count_bias_dq_nodes(model_path):
    model = onnx.load(model_path)
    count = 0
    names = []

    for node in model.graph.node:
        if node.op_type != "DequantizeLinear":
            continue

        text = " ".join([
            node.name.lower(),
            " ".join([x.lower() for x in node.input]),
            " ".join([x.lower() for x in node.output]),
            node.doc_string.lower() if node.doc_string else "",
        ])

        if "bias" in text or "gemm_bias" in text:
            count += 1
            names.append(node.name)

    return count, names[:10]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_model", required=True)
    parser.add_argument("--output_model", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--token_low", type=int, default=0)
    parser.add_argument("--token_high", type=int, default=10000)
    parser.add_argument("--calib_batches", type=int, default=64)
    parser.add_argument("--per_channel", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)

    tmp_qdq = args.output_model.replace(".onnx", ".tmp_qdq.onnx")

    print("Available providers:", ort.get_available_providers())

    inspect_sess = ort.InferenceSession(
        args.fp32_model,
        providers=["CPUExecutionProvider"],
    )

    input_names = [i.name for i in inspect_sess.get_inputs()]

    print("Model inputs:")
    for i in inspect_sess.get_inputs():
        print(" ", i.name, i.shape, i.type)

    reader = RandomTokenCalibrationDataReader(
        input_names=input_names,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        num_batches=args.calib_batches,
        token_low=args.token_low,
        token_high=args.token_high,
    )

    extra_options = {
        # These are the important TensorRT-friendly options.
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "CalibTensorRangeSymmetric": True,

        # Usually safer for TensorRT QDQ.
        "DedicatedQDQPair": True,

        # Some ORT versions recognize this, some may ignore it.
        # It is intended to avoid explicit bias quantization where possible.
        "QuantizeBias": False,
    }

    print("\n[1] Quantizing FP32 -> TensorRT-friendly QDQ INT8")
    print("FP32:", args.fp32_model)
    print("TMP QDQ:", tmp_qdq)
    print("Output:", args.output_model)
    print("per_channel:", args.per_channel)
    print("extra_options:", extra_options)

    quantize_static(
        model_input=args.fp32_model,
        model_output=tmp_qdq,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=args.per_channel,
        reduce_range=False,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options=extra_options,
    )

    print("\n[2] Running shape inference")
    run_shape_inference(
        input_model_path=tmp_qdq,
        output_model_path=args.output_model,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    print("\n[3] Checking QDQ zero points")
    total_zp, nonzero_zp = count_qdq_zero_points(args.output_model)
    print("Q/DQ zero_point initializers:", total_zp)
    print("Non-zero zero_point initializers:", nonzero_zp)

    print("\n[4] Checking bias DQ nodes")
    bias_dq_count, bias_dq_examples = count_bias_dq_nodes(args.output_model)
    print("Bias DQ node count:", bias_dq_count)
    if bias_dq_examples:
        print("Bias DQ examples:")
        for n in bias_dq_examples:
            print(" ", n)

    fp32_size = os.path.getsize(args.fp32_model) / 1024 / 1024
    int8_size = os.path.getsize(args.output_model) / 1024 / 1024

    print("\n[5] Model size")
    print(f"FP32 size: {fp32_size:.3f} MB")
    print(f"INT8 QDQ size: {int8_size:.3f} MB")
    print(f"Reduction: {(1.0 - int8_size / fp32_size) * 100.0:.2f}%")

    print("\nSaved:", args.output_model)


if __name__ == "__main__":
    main()
