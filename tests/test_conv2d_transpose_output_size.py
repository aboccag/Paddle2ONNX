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
"""Save a small program, convert it, and hold onnxruntime to Paddle's result."""
"""conv2d_transpose with output_size, compared with Paddle."""

import numpy as np
import onnx
import paddle
import paddle.nn.functional as F
import pytest
from program_parity import check, convert, run_onnx, static

ATOL = 2e-5


def image(*shape):
    return np.random.RandomState(0).uniform(-1, 1, shape).astype("float32")


def dynamic(arrays):
    """Paddle wants to know the channels of a convolution's input."""
    return [paddle.static.InputSpec([-1, a.shape[1], -1, -1], str(a.dtype), f"x{i}")
            for i, a in enumerate(arrays)]


class Net(paddle.nn.Layer):
    """`size`: None, a constant, or "input" to read the size of a 2nd input."""

    def __init__(self, size=None, kernel=3, stride=2, padding=1, dilation=1,
                 groups=1, output_padding=0):
        super().__init__()
        weight = image(4, 6 // groups, kernel, kernel)
        self.weight = self.create_parameter(
            weight.shape, default_initializer=paddle.nn.initializer.Assign(weight))
        self.size = size
        self.options = dict(stride=stride, padding=padding, dilation=dilation,
                            groups=groups, output_padding=output_padding)

    def forward(self, x, like=None):
        size = paddle.shape(like)[2:] if self.size == "input" else self.size
        return F.conv2d_transpose(x, self.weight, output_size=size, **self.options)


GRID = [
    # kernel, stride, padding, dilation, groups
    (2, 2, 0, 1, 1),
    (3, 2, 1, 1, 1),
    (3, 2, 1, 1, 2),
    (4, 2, 1, 1, 1),
    (3, 3, 0, 1, 1),
    (3, 2, 2, 2, 1),
    (2, 3, 0, 1, 1),
    (3, (2, 3), (0, 1), 1, 1),
]


def sizes(case, h, w):
    """Every output size the input size h x w can have."""
    kernel, stride, padding, dilation, _ = case
    stride, padding = (
        v if isinstance(v, tuple) else (v, v) for v in (stride, padding))
    low = [(n - 1) * s - 2 * p + dilation * (kernel - 1) + 1
           for n, s, p in zip((h, w), stride, padding)]
    return [[low[0] + a, low[1] + b]
            for a in range(stride[0]) for b in range(stride[1])]


def net(size, case):
    return Net(size, *case)


@pytest.mark.parametrize("case", GRID)
def test_size_of_another_input(tmp_path, case):
    feeds = [[image(2, 4, h, w), image(1, 1, *size)]
             for h, w in ((5, 7), (4, 3)) for size in sizes(case, h, w)]
    check(net("input", case), feeds[0], tmp_path, dynamic(feeds[0]), others=feeds[1:], atol=ATOL)


@pytest.mark.parametrize("opset", [11, 12, 13, 14, 15, 16])
def test_opsets(tmp_path, opset):
    x = [image(2, 4, 5, 7), image(1, 1, 10, 14)]
    check(net("input", GRID[1]), x, tmp_path, dynamic(x), opset=opset, atol=ATOL)


@pytest.mark.parametrize("specs", [static, dynamic])
@pytest.mark.parametrize("case", GRID)
def test_constant_size(tmp_path, case, specs):
    x = [image(2, 4, 5, 7)]
    for i, size in enumerate(sizes(case, 5, 7)):
        folder = tmp_path / str(i)
        folder.mkdir()
        check(net(size, case), x, folder, specs(x), atol=ATOL)


@pytest.mark.parametrize("specs", [static, dynamic])
def test_without_a_size(tmp_path, specs):
    x = [image(2, 4, 5, 7)]
    check(Net(), x, tmp_path, specs(x), atol=ATOL)


def test_output_padding_still_works(tmp_path):
    x = [image(2, 4, 5, 7)]
    check(Net(output_padding=1), x, tmp_path, dynamic(x), atol=ATOL)


@pytest.mark.parametrize("stride,dilation", [(2, 1), (3, 1), ((1, 2), 1), (2, 2), (1, 2)])
@pytest.mark.parametrize("kernel", [2, 3, 4, 5])
def test_same_padding(tmp_path, kernel, stride, dilation):
    """Paddle pads by the input's size, and ignores the dilation."""
    strides = stride if isinstance(stride, tuple) else (stride, stride)
    for i, (h, w) in enumerate([(5, 7), (6, 8), (7, 6)]):
        low = [(n - 1) * s + kernel - max(((n + s - 1) // s - 1) * s + kernel - n, 0)
               for n, s in zip((h, w), strides)]
        for j, size in enumerate({tuple(l + s - 1 for l, s in zip(low, strides)),
                                  tuple(low)}):
            x = [image(2, 4, h, w)]
            folder = tmp_path / f"{i}{j}"
            folder.mkdir()
            check(Net(list(size), kernel, stride, "SAME", dilation), x, folder,
                  static(x), atol=ATOL)


@pytest.mark.parametrize("n", [5, 6, 7, 8])
@pytest.mark.parametrize("kernel", [2, 3, 4, 5])
def test_same_padding_doubles_the_size(tmp_path, kernel, n):
    x = [image(2, 4, n, n)]
    path = check(Net([2 * n, 2 * n], kernel, 2, "SAME"), x, tmp_path, static(x),
                 atol=ATOL)
    node = [m for m in onnx.load(path).graph.node if m.op_type == "ConvTranspose"][0]
    # The graph is only another one where auto_pad was wrong.
    auto_pad = any(a.name == "auto_pad" for a in node.attribute)
    assert auto_pad == (kernel % 2 == 0 or n % 2 == 0)


@pytest.mark.parametrize("size", ["input", [10, 14]])
def test_same_padding_on_a_dynamic_size_is_refused(tmp_path, capfd, size):
    x = [image(2, 4, 5, 7), image(1, 1, 10, 14)][:2 if size == "input" else 1]
    with pytest.raises(Exception):
        convert(Net(size, padding="SAME"), dynamic(x), tmp_path)
    captured = capfd.readouterr()
    assert "SAME padding is not supported on a dynamic size" in (
        captured.out + captured.err)


@pytest.mark.parametrize("n", [5, 6, 7, 8])
@pytest.mark.parametrize("stride,dilation,output_padding", [
    (1, 1, 0), (2, 1, 0), (3, 1, 0), ((1, 2), 1, 0), (1, 2, 0), (2, 2, 0),
    (2, 1, 1), (3, 1, 2)])
@pytest.mark.parametrize("kernel", [1, 2, 3, 4, 5])
def test_same_padding_without_a_size(tmp_path, kernel, stride, dilation,
                                     output_padding, n):
    class Same(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.w = self.create_parameter([4, 2, kernel, kernel])

        def forward(self, x):
            return paddle.nn.functional.conv2d_transpose(
                x, self.w, stride=stride, padding="SAME", dilation=dilation,
                output_padding=output_padding)

    x = [image(2, 4, n, n + 2)]
    path = check(Same(), x, tmp_path, static(x), atol=ATOL)
    node = [m for m in onnx.load(path).graph.node if m.op_type == "ConvTranspose"][0]
    # The graph is only another one where auto_pad was wrong.
    strides = stride if isinstance(stride, tuple) else (stride, stride)
    right = dilation == 1 and all(
        max((-(-i // s) - 1) * s + kernel - i, 0)
        == max(kernel - s + output_padding, 0)
        for i, s in zip((n, n + 2), strides))
    assert any(a.name == "auto_pad" for a in node.attribute) == right


@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("kernel,stride,dilation", [
    (1, 1, 1), (3, 1, 1), (1, 2, 1), (2, 2, 1), (3, 2, 1), (4, 2, 1), (2, 3, 1),
    (3, 3, 1), (3, 1, 2), ((1, 3), (1, 2), 1), ((3, 1), (1, 2), 1)])
def test_warning_of_same_padding_on_a_dynamic_size(tmp_path, capfd, kernel, stride,
                                                   dilation, depthwise):
    """Given exactly when the output is wrong at one of the sizes."""
    h, w = kernel if isinstance(kernel, tuple) else (kernel, kernel)

    class Same(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.w = self.create_parameter([4, 1 if depthwise else 2, h, w])

        def forward(self, x):
            return F.conv2d_transpose(x, self.w, stride=stride, padding="SAME",
                                      dilation=dilation,
                                      groups=4 if depthwise else 1)

    net = Same()
    feeds = [[image(2, 4, n, m)] for n, m in [(6, 6), (5, 6), (6, 5), (7, 8), (8, 7)]]
    path = convert(net, dynamic(feeds[0]), tmp_path)
    out = capfd.readouterr()
    node, = [m for m in onnx.load(path).graph.node if m.op_type == "ConvTranspose"]
    assert any(a.name == "auto_pad" for a in node.attribute)
    wrong = False
    for feed in feeds:
        want, got = net(paddle.to_tensor(feed[0])).numpy(), run_onnx(path, feed)[0]
        wrong |= want.shape != got.shape or not np.allclose(want, got, atol=ATOL)
    text = out.out + out.err
    name = "depthwise_conv2d_transpose" if depthwise else "pd_op.conv2d_transpose"
    assert (f"{name}] SAME padding on a dynamic size" in text) == wrong
    assert ("not a multiple of the stride" in text) == wrong
