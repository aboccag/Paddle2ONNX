# Copyright (c) 2026  PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""gelu(x, approximate=True) is another curve than the exact one, up to 4.7e-4 away: the ONNX must follow the one asked.

Run it twice: as is for the PIR programs, and with FLAGS_enable_pir_api=0 for the older ones, which have their own parser."""

import os

import numpy as np
import onnx
import onnxruntime as ort
import paddle
import pytest

import paddle2onnx

OPSETS = range(9, 22)  # gelu needs 9; the exporter stops at 21


class Net(paddle.nn.Layer):
    def __init__(self, approximate):
        super().__init__()
        self.approximate = approximate

    def forward(self, x):
        return paddle.nn.functional.gelu(x, approximate=self.approximate)


def _save(tmp_path, approximate, dtype, shape):
    """A program holding one gelu op, in the format of this process."""
    if os.environ.get("FLAGS_enable_pir_api", "1") != "0":
        net = Net(approximate)
        net.eval()
        spec = [paddle.static.InputSpec(shape, dtype, "x")]
        paddle.jit.save(paddle.jit.to_static(net, input_spec=spec, full_graph=True), str(tmp_path / "m"))
        return tmp_path / "m.json"
    # The old format: this Paddle's gelu() no longer writes the op there, so it is appended by hand, as older Paddles saved it.
    paddle.enable_static()
    try:
        main = paddle.static.Program()
        with paddle.static.program_guard(main, paddle.static.Program()):
            x = paddle.static.data("x", shape, dtype)
            out = main.global_block().create_var(name="y", dtype=x.dtype, shape=x.shape)
            main.global_block().append_op(type="gelu", inputs={"X": x}, outputs={"Out": out}, attrs={"approximate": approximate})
            paddle.static.save_inference_model(str(tmp_path / "m"), [x], [out], paddle.static.Executor(paddle.CPUPlace()), program=main)
    finally:
        paddle.disable_static()
    return tmp_path / "m.pdmodel"


def _convert(tmp_path, approximate, opset, dtype, shape):
    program = _save(tmp_path, approximate, dtype, shape)
    paddle2onnx.export(str(program), "", str(tmp_path / "m.onnx"), opset_version=opset, auto_upgrade_opset=False)
    model = onnx.load(str(tmp_path / "m.onnx"))
    onnx.checker.check_model(model, full_check=True)
    return model


def _exact_and_tanh(x):
    return [paddle.nn.functional.gelu(paddle.to_tensor(x), approximate=a).numpy() for a in (False, True)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("opset", OPSETS)
def test_each_form_at_each_opset(tmp_path, opset, approximate, dtype):
    model = _convert(tmp_path, approximate, opset, dtype, [None, 201])

    assert [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")] == [opset]
    ops = [n.op_type for n in model.graph.node]
    assert ("Tanh" in ops, "Erf" in ops) == (approximate, not approximate)

    x = np.concatenate([np.linspace(-6, 6, 201), np.linspace(-40, 40, 201)]).reshape(2, 201).astype(dtype)
    exact, tanh = _exact_and_tanh(x)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    (y,) = session.run(None, {session.get_inputs()[0].name: x})

    assert y.dtype == x.dtype
    asked, other = (tanh, exact) if approximate else (exact, tanh)
    assert np.abs(y - asked).max() < 5e-6
    assert np.abs(y - other).max() > 1e-4  # the two curves are told apart


def test_a_scalar(tmp_path):
    model = _convert(tmp_path, True, 14, "float32", [])
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.array(-0.75, dtype="float32")
    (y,) = session.run(None, {session.get_inputs()[0].name: x})
    assert abs(y - _exact_and_tanh(x)[1]) < 1e-6
