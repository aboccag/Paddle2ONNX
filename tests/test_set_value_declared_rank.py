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
"""x[:, j] = value where value's declared rank is higher than its real one.

Paddle's shape inference keeps the dynamic dimensions that squeeze() removes,
as in ParseQ's decoder.
"""

import numpy as np
import paddle
import pytest
from program_parity import check


class SetColumn(paddle.nn.Layer):
    def __init__(self, squeeze):
        super().__init__()
        self.squeeze = squeeze

    def forward(self, x, y):
        z = x + 0
        z[:, 1] = y.squeeze() if self.squeeze else y
        return z


def feed(batch, *value):
    rng = np.random.RandomState(batch)
    return [rng.rand(batch, 5, 4).astype("float32"),
            rng.rand(*value).astype("float32")]


def specs(value):
    return [paddle.static.InputSpec([-1, 5, 4], "float32", "x0"),
            paddle.static.InputSpec(value, "float32", "x1")]


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("shape", [[-1, -1, 4], [-1, -1, -1]])
def test_squeezed_value(tmp_path, shape, optimize_tool):
    check(SetColumn(True), feed(3, 3, 1, 4), tmp_path, specs(shape), opset=17,
          others=[feed(1, 1, 1, 4), feed(2, 2, 1, 4)],
          optimize_tool=optimize_tool)


@pytest.mark.parametrize(
    "spec,shape", [([-1, 4], (3, 4)), ([-1, -1], (1, 4)), ([1], (1,))])
def test_true_rank(tmp_path, spec, shape):
    check(SetColumn(False), feed(3, *shape), tmp_path, specs(spec), opset=17)
