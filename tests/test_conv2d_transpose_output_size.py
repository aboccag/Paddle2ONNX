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
import paddle
import paddle.nn.functional as F
import pytest
from program_parity import check, convert, static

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


def test_same_padding_with_a_size_is_refused(tmp_path, capfd):
    x = [image(2, 4, 5, 7), image(1, 1, 10, 14)]
    with pytest.raises(Exception):
        convert(Net("input", padding="SAME"), dynamic(x), tmp_path)
    captured = capfd.readouterr()
    assert "SAME padding is not supported" in captured.out + captured.err
