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
"""diag: a vector to a matrix, a matrix to its diagonal."""

import numpy as np
import onnx
import paddle
import pytest
from program_parity import check, convert, dynamic, static

OPSETS = [11, 12, 13, 14, 15, 16]


class Diag(paddle.nn.Layer):
    def __init__(self, offset=0, padding_value=0):
        super().__init__()
        self.offset, self.padding_value = offset, padding_value

    def forward(self, x):
        return paddle.diag(x, self.offset, self.padding_value)


def values(*shape, dtype="float32"):
    x = np.arange(1, np.prod(shape) + 1).reshape(shape)
    return x.astype(dtype)


@pytest.mark.parametrize("offset", [0, 1, -1, 3, -4])
@pytest.mark.parametrize("opset", OPSETS)
def test_vector(tmp_path, offset, opset):
    check(Diag(offset, 7), [values(4)], tmp_path, opset=opset,
          others=[[values(1)], [values(9)]])


@pytest.mark.parametrize("offset", [0, 1, -1, 2, -3])
def test_infinite_values_leave_the_padding_alone(tmp_path, offset):
    """CCNet masks its own position with diag(-inf); -inf * 0 is NaN."""
    x = np.array([-np.inf, np.inf, np.nan, 2], "float32")
    path = check(Diag(offset), [x], tmp_path)
    assert path


def test_infinite_padding(tmp_path):
    check(Diag(1, float("-inf")), [values(3)], tmp_path)


@pytest.mark.parametrize("offset", [0, 1, -1, 2, -2, 3, 4, -5, 6, -9])
@pytest.mark.parametrize("opset", OPSETS)
def test_matrix(tmp_path, offset, opset):
    check(Diag(offset, 7), [values(3, 5)], tmp_path, opset=opset,
          others=[[values(5, 3)], [values(4, 4)], [values(1, 6)]])


@pytest.mark.parametrize("specs", [static, dynamic])
@pytest.mark.parametrize("optimize_tool", ["polygraphy", "None"])
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("shape", [(4,), (3, 5)])
def test_dtypes(tmp_path, shape, dtype, optimize_tool, specs):
    x = values(*shape, dtype=dtype)
    check(Diag(1, 1.7), [x], tmp_path, specs=specs([x]),
          optimize_tool=optimize_tool)


def test_ccnet_mask(tmp_path):
    class Mask(paddle.nn.Layer):
        def forward(self, x):
            b, _, h, w = paddle.shape(x)
            diagonal = paddle.tile(paddle.to_tensor([float("-inf")]), [h])
            mask = paddle.diag(diagonal, 0).unsqueeze(0)
            return paddle.nn.functional.softmax(x[:, 0, :, :1] + mask, -1)

    x = np.random.RandomState(0).randn(2, 3, 5, 4).astype("float32")
    y = np.random.RandomState(1).randn(1, 3, 8, 2).astype("float32")
    check(Mask(), [x], tmp_path, others=[[y]], atol=1e-6)


@pytest.mark.parametrize("net", [
    lambda x: paddle.diag(x.squeeze()),
    lambda x: paddle.diag(x.squeeze()).sum(),
    lambda x: paddle.diag(paddle.exp(x.squeeze())),
    lambda x: paddle.diag(x.reshape(paddle.shape(x.squeeze()))),
])
def test_rank_known_at_run_time_only_is_refused(tmp_path, capfd, net):
    """A vector or a matrix: squeeze() keeps the dynamic dimensions declared."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            return net(x)

    with pytest.raises(Exception):
        convert(Net(), dynamic([values(3, 1)]), tmp_path)
    out = capfd.readouterr()
    assert "Pass the axes to squeeze()" in out.out + out.err


@pytest.mark.parametrize("net,first,other", [
    (lambda x: paddle.diag(x.squeeze(1)).sum(-1), (3, 1), (5, 1)),
    (lambda x: paddle.diag(x.squeeze().reshape([-1, 3])) * 2, (3, 1), (3, 6)),
    (lambda x: paddle.concat([paddle.diag(x)] * 2, -1), (3, 1), (3, 4)),
])
def test_rank_that_is_certain(tmp_path, net, first, other):
    class Net(paddle.nn.Layer):
        def forward(self, x):
            return net(x)

    path = check(Net(), [values(*first)], tmp_path, others=[[values(*other)]],
                 atol=1e-5)
    assert "If" not in [n.op_type for n in onnx.load(path).graph.node]


@pytest.mark.parametrize("specs", [static, dynamic])
@pytest.mark.parametrize("offset", [0, 2, -1])
@pytest.mark.parametrize("opset", [11, 13, 14])
def test_empty_vector(tmp_path, offset, specs, opset):
    x = [values(0)]
    check(Diag(offset, 7), x, tmp_path, specs=specs(x), opset=opset)
