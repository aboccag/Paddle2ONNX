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
"""memcpy moves a tensor between devices, which an ONNX graph does not see."""

import numpy as np
import paddle
import pytest
from program_parity import check

OPSETS = [11, 12, 13, 14, 15, 16]


def saved_ops(tmp_path):
    return (tmp_path / "model.json").read_text().count('"1.memcpy"')


@pytest.mark.parametrize("opset", OPSETS)
@pytest.mark.parametrize("dtype", ["bool", "int32", "int64", "float32", "float64"])
def test_copy(tmp_path, dtype, opset):
    class Net(paddle.nn.Layer):
        def forward(self, x):
            return x.cpu(), paddle.concat([x.cpu(), x], 0)

    x = np.arange(6).reshape(2, 3).astype(dtype)
    check(Net(), [x], tmp_path, opset=opset, others=[[x[:1]]])
    assert saved_ops(tmp_path) == 2


def test_in_both_branches(tmp_path):
    class Net(paddle.nn.Layer):
        def forward(self, x):
            if x.sum() > 0:
                y = x.cpu() * 2
            else:
                y = x.cpu()
            return y

    x = np.arange(1, 4).astype("float32")
    check(Net(), [x], tmp_path, others=[[-x]])
    assert saved_ops(tmp_path) == 2


def test_in_a_loop(tmp_path):
    class Net(paddle.nn.Layer):
        def forward(self, x):
            i = paddle.zeros([], "int64")
            while i < x.shape[0]:
                x = x.cpu() + 1
                i = i + 1
            return x

    x = np.arange(4).astype("float32")
    check(Net(), [x], tmp_path, others=[[x[:2]]])
    assert saved_ops(tmp_path) == 1
