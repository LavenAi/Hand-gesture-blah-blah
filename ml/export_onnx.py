"""Export a trained StandardScaler + MLPClassifier pipeline to a validated ONNX opset-13 model.

Graph topology:
  features [batch, 192]
    -> Sub(mean) -> Div(scale)                    # embedded StandardScaler
    -> Gemm(W_0, b_0) -> Relu                     # hidden layer 1
    -> ...                                        # any additional hidden layers
    -> Gemm(W_last, b_last) -> Softmax(axis=1)    # probabilities [batch, num_classes]

Produces a compact (<150 KB) universal ONNX model compatible with both Python
ONNX Runtime and browser ONNX Runtime Web (WASM / WebGPU).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper
import onnxruntime as ort
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def export_mlp_to_onnx(
    scaler: StandardScaler,
    mlp: MLPClassifier,
    out_path: Path | str,
    *,
    verify_sample: np.ndarray | None = None,
) -> dict:
    """Serialize StandardScaler + ReLU MLPClassifier into a standard ONNX graph."""
    if mlp.activation != "relu":
        raise ValueError(f"ONNX exporter expects relu activation, got {mlp.activation!r}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    in_dim = int(scaler.mean_.shape[0])
    num_classes = int(len(mlp.classes_))

    initializers = []
    nodes = []

    # 1. StandardScaler: (x - mean) / scale
    mean_arr = scaler.mean_.astype(np.float32)
    scale_arr = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    initializers.append(numpy_helper.from_array(mean_arr, name="scaler_mean"))
    initializers.append(numpy_helper.from_array(scale_arr, name="scaler_scale"))

    nodes.append(helper.make_node("Sub", ["features", "scaler_mean"], ["centered"]))
    nodes.append(helper.make_node("Div", ["centered", "scaler_scale"], ["scaled"]))

    prev = "scaled"
    num_layers = len(mlp.coefs_)
    for idx, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        w_f32 = np.asarray(w, dtype=np.float32)
        b_f32 = np.asarray(b, dtype=np.float32)

        # Handle binary classification edge case where sklearn emits 1 logit
        if idx == num_layers - 1 and w_f32.shape[1] == 1 and num_classes == 2:
            w_f32 = np.concatenate([-w_f32, w_f32], axis=1)
            b_f32 = np.concatenate([-b_f32, b_f32], axis=0)

        w_name = f"W_{idx}"
        b_name = f"b_{idx}"
        initializers.append(numpy_helper.from_array(w_f32, name=w_name))
        initializers.append(numpy_helper.from_array(b_f32, name=b_name))

        linear_out = f"linear_{idx}"
        nodes.append(
            helper.make_node("Gemm", [prev, w_name, b_name], [linear_out], transB=0)
        )

        if idx < num_layers - 1:
            act_out = f"relu_{idx}"
            nodes.append(helper.make_node("Relu", [linear_out], [act_out]))
            prev = act_out
        else:
            nodes.append(
                helper.make_node("Softmax", [linear_out], ["probabilities"], axis=1)
            )

    graph = helper.make_graph(
        nodes=nodes,
        name="lsl_gesture_mlp_classifier",
        inputs=[
            helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", in_dim])
        ],
        outputs=[
            helper.make_tensor_value_info(
                "probabilities", TensorProto.FLOAT, ["batch", num_classes]
            )
        ],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        producer_name="Hand-gesture-blah-blah CRISP-ML Pipeline",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 8
    checker.check_model(model)
    onnx.save(model, str(out_file))

    info = {
        "onnx_path": str(out_file),
        "size_bytes": out_file.stat().st_size,
        "input_dim": in_dim,
        "num_classes": num_classes,
        "opset": 13,
    }

    if verify_sample is not None and len(verify_sample) > 0:
        x_check = np.asarray(verify_sample, dtype=np.float32)
        sk_probs = mlp.predict_proba(scaler.transform(x_check)).astype(np.float32)
        sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
        (ort_probs,) = sess.run(None, {"features": x_check})
        max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
        if max_diff > 1e-4:
            raise RuntimeError(
                f"ONNX export parity check failed: max abs diff = {max_diff:.6f}"
            )
        info["max_parity_diff"] = max_diff

    return info
