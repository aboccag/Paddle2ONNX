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
"""expand_as reads a target shape that is only known at run time."""

import numpy as np
import paddle
import pytest
from program_parity import check


class ExpandAs(paddle.nn.Layer):
    def forward(self, x, y):
        return paddle.expand_as(x, y)


def ones(*shape, dtype="float32"):
    return np.arange(np.prod(shape)).reshape(shape).astype(dtype)


def specs(x, y, dtype="float32"):
    return [paddle.static.InputSpec(x, dtype, "x0"),
            paddle.static.InputSpec(y, "float32", "x1")]


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("opset", [11, 13, 14, 16])
@pytest.mark.parametrize("dtype", ["int64", "float32"])
def test_new_leading_axis(tmp_path, dtype, opset, optimize_tool):
    check(ExpandAs(), [ones(1, 3, dtype=dtype), ones(2, 4, 3)], tmp_path,
          specs([-1, -1], [-1, -1, -1], dtype), opset=opset,
          others=[[ones(4, 1, dtype=dtype), ones(1, 4, 3)],
                  [ones(4, 3, dtype=dtype), ones(5, 4, 3)]],
          optimize_tool=optimize_tool)


def test_partly_dynamic(tmp_path):
    check(ExpandAs(), [ones(2, 1, 3), ones(2, 4, 3)], tmp_path,
          specs([-1, 1, 3], [-1, -1, 3]),
          others=[[ones(1, 1, 3), ones(3, 2, 3)]])


def test_static(tmp_path):
    check(ExpandAs(), [ones(1, 3), ones(2, 4, 3)], tmp_path,
          specs([1, 3], [2, 4, 3]))
