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
"""The indices of max_pool2d(return_mask=True), compared with Paddle."""

import numpy as np
import paddle
import paddle.nn.functional as F
import pytest
from program_parity import check, convert, static

OPSETS = [11, 12, 13, 14, 15, 16]


def image(*shape, dtype="float32"):
    return np.random.RandomState(0).randn(*shape).astype(dtype)


class PoolWithIndices(paddle.nn.Layer):
    def __init__(self, kernel, stride, padding, ceil_mode=False, adaptive=None):
        super().__init__()
        self.args = kernel, stride, padding
        self.ceil_mode, self.adaptive = ceil_mode, adaptive

    def forward(self, x):
        if self.adaptive:
            return F.adaptive_max_pool2d(x, self.adaptive, return_mask=True)
        return F.max_pool2d(
            x, *self.args, return_mask=True, ceil_mode=self.ceil_mode)


@pytest.mark.parametrize("opset", OPSETS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pool_indices(tmp_path, dtype, opset):
    x = image(2, 3, 8, 12, dtype=dtype)
    # Distinct as float64 and equal as float32; and real ties.
    y = 1 + 1e-12 * image(3, 2, 7, 9, dtype=dtype)
    z = np.round(image(1, 4, 10, 6, dtype=dtype))
    check(PoolWithIndices(2, 2, 0), [x], tmp_path, opset=opset, others=[[y], [z]])


@pytest.mark.parametrize("kernel,stride,padding", [
    (3, 2, 1), (3, 1, 0), ((2, 3), (1, 2), (0, 1)), (1, 1, 0), (2, 3, 0)])
def test_pool_indices_of_other_windows(tmp_path, kernel, stride, padding):
    check(PoolWithIndices(kernel, stride, padding), [image(2, 3, 8, 12)],
          tmp_path, others=[[image(1, 2, 9, 7)], [image(1, 1, 11, 10)]])


@pytest.mark.parametrize("kernel,stride", [(2, 2), (3, 2), (3, 3)])
def test_pool_indices_with_ceil_mode(tmp_path, kernel, stride):
    check(PoolWithIndices(kernel, stride, 0, True), [image(2, 3, 8, 12)],
          tmp_path, others=[[image(1, 2, 9, 7)], [image(1, 1, 11, 10)]])


@pytest.mark.parametrize("net", [
    PoolWithIndices(3, 2, 1, ceil_mode=True),
    PoolWithIndices(2, 3, 0, ceil_mode=True),
    PoolWithIndices(1, 1, 0, adaptive=2),
])
def test_pool_indices_refused(tmp_path, net, capfd):
    feed = [image(1, 2, 8, 8)]
    with pytest.raises(Exception):
        convert(net, static(feed), tmp_path)
    captured = capfd.readouterr()
    assert "The indices of a" in captured.out + captured.err
