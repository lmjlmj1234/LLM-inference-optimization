import argparse
import numpy as np
import onnx
from onnx import numpy_helper


def get_attr_int(node, name, default=None):
    for a in node.attribute:
        if a.name == name and a.type == onnx.AttributeProto.INT:
            return a.i
    return default


def make_broadcast_shape(arr_ndim, scale_shape, axis):
    shape = [1] * arr_ndim
    if len(scale_shape) == 0:
        return shape

    if len(scale_shape) == 1:
        shape[axis] = scale_shape[0]
        return shape

    for i, d in enumerate(scale_shape):
        idx = axis + i
        if 0 <= idx < arr_ndim:
            shape[idx] = d
    return shape


def dequantize_const(q, scale, zp=None, axis=None):
    qf = q.astype(np.float32)
    sf = scale.astype(np.float32)

    if zp is None:
        zpf = np.array(0, dtype=np.float32)
    else:
        zpf = zp.astype(np.float32)

    if sf.ndim == 0 or sf.size == 1:
        s = float(sf.reshape(-1)[0])
        z = float(zpf.reshape(-1)[0]) if zpf.size == 1 else 0.0
        return (qf - z) * s

    if axis is None:
        axis = 0
    if axis < 0:
        axis += qf.ndim

    scale_bshape = make_broadcast_shape(qf.ndim, sf.shape, axis)
    sf_b = sf.reshape(scale_bshape)

    if zpf.ndim == 0 or zpf.size == 1:
        zpf_b = float(zpf.reshape(-1)[0])
    else:
        zp_bshape = make_broadcast_shape(qf.ndim, zpf.shape, axis)
        zpf_b = zpf.reshape(zp_bshape)

    return (qf - zpf_b) * sf_b


def is_bias_dq(node):
    if node.op_type != "DequantizeLinear":
        return False

    text = " ".join([
        node.name.lower(),
        node.doc_string.lower() if node.doc_string else "",
        " ".join(x.lower() for x in node.input),
        " ".join(x.lower() for x in node.output),
    ])

    return (
        "bias" in text
        or "gemm_bias" in text
        or "bias dq node" in text
    )


def remove_unused_initializers(model):
    graph = model.graph
    used = set()

    for node in graph.node:
        for x in node.input:
            if x:
                used.add(x)

    for out in graph.output:
        used.add(out.name)

    new_inits = []
    removed = 0
    for init in graph.initializer:
        if init.name in used:
            new_inits.append(init)
        else:
            removed += 1

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    return removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = onnx.load(args.input)
    graph = model.graph

    init_map = {
        init.name: init
        for init in graph.initializer
    }

    existing_init_names = set(init_map.keys())

    new_nodes = []
    new_initializers = []

    patched = 0
    skipped = 0

    for node in graph.node:
        if not is_bias_dq(node):
            new_nodes.append(node)
            continue

        if len(node.input) < 2 or len(node.output) < 1:
            print("[skip] malformed:", node.name)
            new_nodes.append(node)
            skipped += 1
            continue

        q_name = node.input[0]
        scale_name = node.input[1]
        zp_name = node.input[2] if len(node.input) >= 3 else None
        out_name = node.output[0]

        if q_name not in init_map or scale_name not in init_map:
            print("[skip] non-constant bias DQ:", node.name)
            new_nodes.append(node)
            skipped += 1
            continue

        q = numpy_helper.to_array(init_map[q_name])
        scale = numpy_helper.to_array(init_map[scale_name])
        zp = numpy_helper.to_array(init_map[zp_name]) if zp_name and zp_name in init_map else None
        axis = get_attr_int(node, "axis", None)

        try:
            dq = dequantize_const(q, scale, zp, axis).astype(np.float32)
        except Exception as e:
            print("[skip] failed:", node.name, repr(e))
            new_nodes.append(node)
            skipped += 1
            continue

        if out_name not in existing_init_names:
            new_initializers.append(numpy_helper.from_array(dq, name=out_name))
            existing_init_names.add(out_name)

        print("[patch]", node.name, "->", out_name, "shape", dq.shape)
        patched += 1

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_initializers)

    removed = remove_unused_initializers(model)

    onnx.checker.check_model(model)
    onnx.save(model, args.output)

    print("=" * 80)
    print("Input:", args.input)
    print("Output:", args.output)
    print("Patched bias DQ nodes:", patched)
    print("Skipped:", skipped)
    print("Removed unused initializers:", removed)


if __name__ == "__main__":
    main()
