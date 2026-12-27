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
"""A 0-D tensor stays 0-D through the ops that carry a constant of shape [1]."""

import numpy as np
import onnx
import paddle
import pytest
from program_parity import check


class Apply(paddle.nn.Layer):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        if self.op == "scale":
            return x * 2 + 1
        if self.op == "scale_no_bias":
            return x * 3
        if self.op == "bias_first":
            return paddle.scale(x, 2.0, 1.0, bias_after_scale=False)
        if self.op == "neg":
            return -x
        if self.op == "full_like":
            return paddle.full_like(x, 3)
        return paddle.where(x > 1, x, x + 1)


OPS = ["scale", "scale_no_bias", "bias_first", "neg", "full_like", "where"]


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("opset", [11, 13, 14, 16])
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64"])
@pytest.mark.parametrize("op", OPS)
def test_scalar(tmp_path, op, dtype, opset, optimize_tool):
    check(Apply(op), [np.array(2, dtype)], tmp_path, opset=opset,
          others=[[np.array(-5, dtype)]], optimize_tool=optimize_tool)


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 3)])
@pytest.mark.parametrize("op", OPS)
def test_other_ranks(tmp_path, op, shape):
    check(Apply(op), [np.arange(np.prod(shape), dtype="float32").reshape(shape)],
          tmp_path)


class Uses(paddle.nn.Layer):
    """What becomes of a scaled 0-D tensor `n`, next to a 1-D tensor `y`."""

    def __init__(self, use):
        super().__init__()
        self.use = use

    def forward(self, x, y):
        n = x * 2 + 1
        if self.use == "arange":
            return paddle.arange(0, n), y * 2
        if self.use == "stack":
            return paddle.stack([n, x]), y * 2
        if self.use == "broadcast":
            return y - n
        if self.use == "scalars":
            return (n * 3).astype("float32") + x.astype("float32"), y * 2
        if self.use == "unsqueeze":
            return (n + 1).unsqueeze(0), y * 2
        if self.use == "both":
            return y + n, n - x
        while n < 10:
            n = n + 1
        return n, y * 2


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("use", ["arange", "stack", "broadcast", "scalars",
                                 "unsqueeze", "both", "while"])
def test_uses(tmp_path, use, optimize_tool):
    y = np.arange(4)
    check(Uses(use), [np.array(2), y], tmp_path, others=[[np.array(3), y]],
          optimize_tool=optimize_tool)


def test_loop_counter(tmp_path):
    """A decoder's step counter, in a loop that a branch can end early."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            i = paddle.zeros([], "int64")
            while i < 10:
                x = paddle.clip(x + 1, max=5)
                i = i + 1
                if paddle.equal_all(x, paddle.full_like(x, 5)):
                    break
            return x, i

    check(Net(), [np.array([1, 3])], tmp_path,
          others=[[np.array([5, 5, 5])], [np.array([-20, 0])]])


@pytest.mark.parametrize("net", [
    lambda x: x.squeeze() * 2,
    lambda x: (x.squeeze() + 1) * 2,
    lambda x: (x.squeeze() + x.squeeze()) * 2,
    lambda x: paddle.full_like(x.squeeze(), 3),
    lambda x: x.squeeze().exp() * 2,
    lambda x: x.squeeze().abs().clip(0, 5) + 1,
    lambda x: paddle.nn.functional.sigmoid(x.squeeze()) * 2,
    lambda x: paddle.maximum(x.squeeze(), x.squeeze()) * 2,
    lambda x: paddle.where(x.squeeze() > 0, x.squeeze(), x.squeeze()) * 2,
    lambda x: paddle.full_like(x.squeeze().abs(), 3),
    lambda x: paddle.stack([x.squeeze() * 2, x.squeeze() * 3]),
    lambda x: paddle.equal_all(x.squeeze().exp() * 2,
                               (x.exp() * 2).squeeze()).astype("int64"),
    lambda x: x.exp().reshape(paddle.shape(x.squeeze())) * 2,
    lambda x: paddle.full_like(x.reshape(paddle.shape(x.squeeze())), 3),
    lambda x: paddle.equal_all(
        x.exp().reshape(paddle.shape(x.squeeze())) * 2,
        (x.exp() * 2).squeeze()).astype("int64"),
])
def test_scalar_at_run_time_only(tmp_path, net):
    """squeeze() keeps the dynamic dimensions in the shape Paddle declares."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            return net(x)

    one = np.ones([1, 1], "float32")
    check(Net(), [one], tmp_path, others=[[np.ones([2, 3], "float32")],
                                          [np.ones([4, 1], "float32")]], atol=1e-6)


@pytest.mark.parametrize("opset", [11, 13, 14])
def test_squeeze_without_axes_declares_no_wrong_shape(tmp_path, opset):
    """An empty list of axes means "none" to ONNX and "every 1" to onnxruntime."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            return x.squeeze()

    one = np.ones([1, 1], "float32")
    path = check(Net(), [one], tmp_path, opset=opset,
                 others=[[np.ones([2, 3], "float32")], [np.ones([1, 3], "float32")]])
    graph = onnx.shape_inference.infer_shapes(onnx.load(path)).graph
    squeeze, = [n for n in graph.node if n.op_type == "Squeeze"]
    assert len(squeeze.input) == 1


class LoopResult(paddle.nn.Layer):
    def forward(self, x, n):
        y = x.squeeze().exp()
        i = paddle.zeros([], "int64")
        while i < n:
            y = y + y
            i = i + 1
        return y * 3


class LoopArgument(paddle.nn.Layer):
    def forward(self, x, n):
        y = x.squeeze().exp()
        i = paddle.zeros([], "int64")
        while i < n:
            y = y * 2
            i = i + 1
        return y


class BranchResult(paddle.nn.Layer):
    def forward(self, x, n):
        if n > 1:
            y = x.squeeze().exp()
        else:
            y = x.squeeze().abs()
        return y * 3


class BranchCapture(paddle.nn.Layer):
    def forward(self, x, n):
        y = x.squeeze().exp()
        if n > 1:
            y = y * 2
        else:
            y = y * 3
        return y


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("net", [LoopResult, LoopArgument, BranchResult,
                                 BranchCapture])
def test_scalar_through_a_block(tmp_path, net, n):
    one, n = np.ones([1, 1], "float32"), np.array(n)
    check(net(), [one, n], tmp_path, others=[[np.ones([2, 3], "float32"), n]],
          atol=1e-4)


def test_scalar_in_a_loop_or_a_branch(tmp_path):
    class Net(paddle.nn.Layer):
        def forward(self, x, n):
            y = x.squeeze().exp()
            i = paddle.zeros([], "int64")
            while i < n:
                y = y * 2
                i = i + 1
            return y * 3

    one, n = np.ones([1, 1], "float32"), np.array(2)
    check(Net(), [one, n], tmp_path, others=[[np.ones([2, 3], "float32"), n]],
          atol=1e-4)


def test_known_ranks_keep_the_constant_as_it_is(tmp_path):
    """All dimensions dynamic, and no squeeze() without axes before."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            return x.exp() * 2 + x.unsqueeze(0).squeeze(0) * 3

    path = check(Net(), [np.ones([2, 3], "float32")], tmp_path, atol=1e-6)
    ops = [n.op_type for n in onnx.load(path).graph.node]
    assert ops.count("Squeeze") == 1
