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
"""equal_all: one bool, false when the shapes differ."""

import numpy as np
import paddle
import pytest
from program_parity import check, dynamic, static

OPSETS = [11, 12, 13, 14, 15, 16]


class EqualAll(paddle.nn.Layer):
    """Through a cast, as Paddle declares the output float32 and returns bool."""

    def forward(self, x, y):
        return paddle.equal_all(x, y).astype("int64")


ONES = np.ones([2, 3], "float32")
PAIRS = [
    (ONES, ONES),
    (ONES, ONES * np.float32(1 + 1e-7)),
    (ONES, np.ones([3, 2], "float32")),
    (ONES, np.ones([2, 1], "float32")),  # broadcasts
    (np.ones([1, 1], "float32"), ONES),
    (ONES, np.ones([4, 3], "float32")),  # the first six values are the same
    (np.ones([4, 3], "float32"), ONES),
    (np.zeros([4, 3], "float32"), np.zeros([2, 3], "float32")),
    (ONES * np.inf, ONES * np.inf),
    (ONES * np.nan, ONES * np.nan),
    (np.zeros([0, 3], "float32"), np.zeros([0, 3], "float32")),
    (np.zeros([0, 3], "float32"), np.zeros([0, 4], "float32")),
    (np.zeros([0, 3], "float32"), ONES),
    (ONES, np.zeros([0, 3], "float32")),
]


@pytest.mark.parametrize("opset", OPSETS)
@pytest.mark.parametrize("optimize_tool", ["polygraphy", "None"])
def test_values_and_shapes(tmp_path, opset, optimize_tool):
    check(EqualAll(), list(PAIRS[0]), tmp_path, opset=opset,
          others=[list(p) for p in PAIRS[1:]], optimize_tool=optimize_tool)
    answers = [bool(paddle.equal_all(*map(paddle.to_tensor, p))) for p in PAIRS]
    assert [i for i, a in enumerate(answers) if a] == [0, 8, 10]


@pytest.mark.parametrize("specs", [static, dynamic])
@pytest.mark.parametrize("dtype", ["bool", "int32", "int64", "float32", "float64"])
def test_dtypes(tmp_path, dtype, specs):
    x = np.array([0, 1, 1], dtype)
    y = np.array([0, 1, 0], dtype)
    check(EqualAll(), [x, x], tmp_path, specs=specs([x, x]), others=[[x, y]])


def test_scalars_and_ranks(tmp_path):
    one, two = np.array(1.0, "float32"), np.array(2.0, "float32")
    check(EqualAll(), [one, one], tmp_path, others=[[one, two]])
    check(EqualAll(), [one, one.reshape(1)], tmp_path)
    check(EqualAll(), [ONES, ONES[None]], tmp_path)


def test_as_an_output(tmp_path):
    class Net(paddle.nn.Layer):
        def forward(self, x, y):
            return paddle.equal_all(x, y)

    x = np.arange(3)
    check(Net(), [x, x], tmp_path, others=[[x, x + 1]], same_dtype=False)


def test_stops_a_loop(tmp_path):
    """NRTR's decoder: leave the loop once every line has ended."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            i = paddle.zeros([], "int64")
            while i < 10:
                x = paddle.clip(x + 1, max=5)
                i = i + 1
                if paddle.equal_all(x, paddle.full_like(x, 5)):
                    break
            return x

    check(Net(), [np.array([1, 3])], tmp_path,
          others=[[np.array([5, 5, 5])], [np.array([-20, 0])]])


@pytest.mark.parametrize("opset", OPSETS)
def test_ranks_known_at_run_time_only(tmp_path, opset):
    """squeeze() keeps the dynamic dimensions in the shape Paddle declares."""

    class Net(paddle.nn.Layer):
        def forward(self, x, y):
            return EqualAll()(x.squeeze(), y)

    column = np.array([[1], [2], [3]])
    for i, y in enumerate([np.array([1, 2, 3]), np.ones([3, 3], "int64")]):
        folder = tmp_path / str(i)
        folder.mkdir()
        check(Net(), [column, y], folder, opset=opset,
              others=[[np.ones([3, 1], "int64"), y], [y.reshape(-1, 3), y],
                      [np.ones([1, 1], "int64"), y], [np.ones([3, 3], "int64"), y]])
