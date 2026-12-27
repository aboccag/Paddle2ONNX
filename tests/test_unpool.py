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
"""Max unpooling: indices count within one H x W plane, not the whole tensor."""

import numpy as np
import paddle
import paddle.nn.functional as F
import pytest
from program_parity import check, convert, dynamic, run_onnx, static

OPSETS = [11, 12, 13, 14, 15, 16]


class PoolUnpool(paddle.nn.Layer):
    """What ENet and SegNet do: pool, compute, put back at the indices."""

    def __init__(self, kernel=2, stride=2, padding=0):
        super().__init__()
        self.args = kernel, stride, padding

    def forward(self, x):
        y, indices = F.max_pool2d(x, *self.args, return_mask=True)
        size = [paddle.shape(x)[2], paddle.shape(x)[3]]
        return F.max_unpool2d(y * 3 - 1, indices, *self.args, output_size=size)


class Unpool(paddle.nn.Layer):
    """max_unpool2d, or the operator itself when the size is given: with a
    dynamic input the wrapper compares the size with one computed from -1."""

    def __init__(self, kernel, stride, size):
        super().__init__()
        self.kernel, self.stride, self.size = kernel, stride, size

    def forward(self, x, indices):
        if self.size is not None:
            return paddle._C_ops.unpool(
                x, indices, [self.kernel] * 2, [self.stride] * 2, [0, 0],
                self.size, "NCHW")
        return F.max_unpool2d(
            x, indices, self.kernel, self.stride, output_size=self.size
        )


def image(*shape, dtype="float32"):
    return np.random.RandomState(0).randn(*shape).astype(dtype)


@pytest.mark.parametrize("opset", OPSETS)
@pytest.mark.parametrize("optimize_tool", ["polygraphy", "None"])
def test_dynamic_size(tmp_path, opset, optimize_tool):
    check(PoolUnpool(), [image(2, 3, 8, 12)], tmp_path, opset=opset,
          others=[[image(1, 5, 6, 4)], [image(3, 1, 9, 7)]],
          optimize_tool=optimize_tool)


@pytest.mark.parametrize("kernel,stride,padding", [(3, 3, 0), (2, 3, 0), (3, 3, 1)])
def test_kernels(tmp_path, kernel, stride, padding):
    check(PoolUnpool(kernel, stride, padding), [image(2, 3, 12, 15)], tmp_path)


@pytest.mark.parametrize("specs", [static, dynamic])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_given_size_and_dtypes(tmp_path, dtype, index_dtype, specs):
    x = image(2, 2, 2, 3, dtype="float64") * 100
    planes = [np.random.RandomState(i).permutation(35)[:6] for i in range(4)]
    indices = np.stack(planes).reshape(2, 2, 2, 3)
    feed = [x.astype(dtype), indices.astype(index_dtype)]
    check(Unpool(2, 2, [5, 7]), feed, tmp_path, specs=specs(feed))


def test_default_size(tmp_path):
    feed = [image(1, 2, 2, 2), np.arange(8).reshape(1, 2, 2, 2) * 2 % 16]
    check(Unpool(2, 2, None), feed, tmp_path, specs=static(feed))


def test_index_outside_the_plane_is_an_error(tmp_path):
    """As in Paddle, and not a write into the next channel."""
    feed = [image(1, 2, 2, 2), np.zeros([1, 2, 2, 2], "int64")]
    path = check(Unpool(2, 2, [4, 4]), feed, tmp_path)
    feed[1][0, 0, 1, 1] = 16
    with pytest.raises(Exception, match="out of data bounds|out of bounds"):
        run_onnx(path, feed)


def test_repeated_index_keeps_the_last(tmp_path):
    feed = [image(1, 2, 2, 2), np.full([1, 2, 2, 2], 5)]
    check(Unpool(2, 2, [4, 4]), feed, tmp_path)


def test_default_size_of_a_dynamic_input_is_refused(tmp_path, capfd):
    """max_unpool2d computes it in Python from x.shape, so from -1."""
    feed = [image(1, 2, 2, 2), np.zeros([1, 2, 2, 2], "int64")]
    with pytest.raises(Exception):
        convert(Unpool(2, 2, None), dynamic(feed), tmp_path)
    captured = capfd.readouterr()
    assert "Pass output_size explicitly" in captured.out + captured.err
