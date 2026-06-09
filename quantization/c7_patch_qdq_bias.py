import argparse
import numpy as np
import onnx
from onnx import numpy_helper


def get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == onnx.AttributeProto.INT:
                return a.i
            if a.type == onnx.AttributeProto.FLOAT:
                return a.f
            if a.type == onnx.AttributeProto.STRING:
                return a.s
    return default


def dequantize(q, scale, zp, axis=None):
    q = q.astype(np.float32)
    zp = zp.astype(np.float32)

    if scale.ndim == 0 or scale.size == 1:
        return (q - float(zp.reshape(-1)[0])) * float(scale.reshape(-1)[0])

    # Per-channel scale.
    if axis is None:
        axis = 0

    shape = [1] * q.ndim
    shape[axis] = scale.shape[0]

    scale_b = scale.reshape(shape).astype(np.float32)
    zp_b = zp.reshape(shape).astype(np.float32)

    return (q - zp_b) * scale_b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = onnx.load(args.input)
    graph = model.graph

    init_map = {init.name: init for init in graph.initializer}

    new_nodes = []
    patched = 0

    existing_init_names = set(init_map.keys())
    new_initializers = []

    for node in graph.node:
        if node.op_type != "DequantizeLinear":
            new_nodes.append(node)
            continue

        out_name = node.output[0]

        # Only patch bias DQ nodes.
        if "bias" not in out_name.lower():
            new_nodes.append(node)
            continue

        if len(node.input) < 2:
            new_nodes.append(node)
            continue

        q_name = node.input[0]
        scale_name = node.input[1]
        zp_name = node.input[2] if len(node.input) >= 3 else None

        if q_name not in init_map or scale_name not in init_map:
            new_nodes.append(node)
            continue

        q = numpy_helper.to_array(init_map[q_name])
        scale = numpy_helper.to_array(init_map[scale_name])

        if zp_name is not None and zp_name in init_map:
            zp = numpy_helper.to_array(init_map[zp_name])
        else:
            zp = np.array(0, dtype=q.dtype)

        axis = get_attr(node, "axis", None)

        try:
            dq = dequantize(q, scale, zp, axis=axis).astype(np.float32)
        except Exception as e:
            print(f"Skip {node.name}: failed to dequantize bias: {e}")
            new_nodes.append(node)
            continue

        # Add FP32 initializer with the same name as DQ output.
        if out_name not in existing_init_names:
            new_initializers.append(numpy_helper.from_array(dq, name=out_name))
            existing_init_names.add(out_name)
        else:
            print(f"Initializer already exists for {out_name}, skip adding.")

        # Remove this DequantizeLinear node.
        patched += 1
        print(f"Patched bias DQ node: {node.name} -> initializer {out_name}, shape={dq.shape}")

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_initializers)

    onnx.checker.check_model(model)
    onnx.save(model, args.output)

    print("=" * 80)
    print(f"Input model:  {args.input}")
    print(f"Output model: {args.output}")
    print(f"Patched bias DequantizeLinear nodes: {patched}")


if __name__ == "__main__":
    main()
