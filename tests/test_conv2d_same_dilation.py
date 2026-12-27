# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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
"""padding="SAME" resets the dilation to 1 in Paddle, and so must the graph."""

import numpy as np
import onnx
import paddle
import paddle.nn.functional as F
import pytest
from program_parity import check, static


class Conv(paddle.nn.Layer):
    def __init__(self, kernel, stride, dilation, depthwise=False,
                 data_format="NCHW"):
        super().__init__()
        self.conv = paddle.nn.Conv2D(
            4, 4, kernel, stride, "SAME", dilation, 4 if depthwise else 1,
            data_format=data_format)
        rng = np.random.RandomState(0)
        for p in self.conv.parameters():
            p.set_value(rng.randn(*p.shape).astype("float32"))

    def forward(self, x):
        return self.conv(x)


def image(*shape):
    return np.random.RandomState(1).randn(*shape).astype("float32")


def conv_nodes(path):
    nodes = [n for n in onnx.load(path).graph.node if n.op_type == "Conv"]
    return [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            for n in nodes]


@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("dilation", [2, 3, 4, (1, 2)])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("kernel", [1, 2, 3, (5, 3)])
def test_dynamic_size(tmp_path, kernel, stride, dilation, depthwise):
    spec = [paddle.static.InputSpec([-1, 4, -1, -1], "float32", "x0")]
    path = check(
        Conv(kernel, stride, dilation, depthwise), [image(1, 4, 16, 16)],
        tmp_path, specs=spec, atol=2e-5,
        others=[[image(2, 4, 17, 13)], [image(1, 4, 9, 20)]])
    assert [n["dilations"] for n in conv_nodes(path)] == [[1, 1]]


@pytest.mark.parametrize("opset", [11, 12, 13, 14, 15, 16])
@pytest.mark.parametrize("data_format", ["NCHW", "NHWC"])
def test_layouts(tmp_path, data_format, opset):
    x = image(1, 4, 11, 14)
    x = x if data_format == "NCHW" else x.transpose(0, 2, 3, 1)
    check(Conv(3, 2, 2, data_format=data_format), [x], tmp_path,
          specs=static([x]), atol=2e-5, opset=opset)


def test_paddle_ignores_the_dilation():
    """The premise. If a new Paddle changes it, the mapper has to change."""
    x = paddle.to_tensor(image(1, 4, 17, 13))
    w = paddle.to_tensor(image(4, 4, 3, 3))
    outs = [F.conv2d(x, w, padding="SAME", stride=2, dilation=d).numpy()
            for d in (1, 2, 5)]
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0], outs[2])


def test_explicit_padding_keeps_the_dilation(tmp_path):
    class Net(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.conv = paddle.nn.Conv2D(4, 4, 3, 1, 2, 2)

        def forward(self, x):
            return self.conv(x)

    path = check(Net(), [image(1, 4, 16, 16)], tmp_path, atol=2e-5,
                 specs=[paddle.static.InputSpec([-1, 4, -1, -1], "float32", "x0")])
    assert conv_nodes(path)[0]["dilations"] == [2, 2]
