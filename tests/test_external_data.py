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
"""A model over protobuf's 2 GiB limit keeps its weights beside the graph.

The large model takes about 12 GB of memory, so it is converted only when
P2O_TEST_LARGE_MODEL=1.
"""

import gc
import os

import numpy as np
import onnx
import paddle
import paddle2onnx
import pytest
from program_parity import convert, run_onnx

ROWS, COLUMNS = 25_000, 10_000  # 1 GB of float32


class Net(paddle.nn.Layer):
    def __init__(self, tensors, rows, columns):
        super().__init__()
        self.big = paddle.nn.ParameterList(
            [paddle.create_parameter([rows, columns], "float32")
             for _ in range(tensors)])
        self.small = paddle.create_parameter([100], "float32")
        for i, p in enumerate(self.big):
            # Every row differs, so reading at a wrong offset shows.
            p.set_value(
                paddle.arange(rows, dtype="float32")[:, None].expand(
                    [rows, columns]) + i * rows)

    def forward(self, x):
        rows = [paddle.gather(p, x)[:, ::997] for p in self.big]
        return paddle.concat(rows, 1).sum(1) + self.small.sum()


SPEC = [paddle.static.InputSpec([-1], "int64", "x0")]


def external(path):
    """{tensor: {key: value}} of the tensors saved outside the graph."""
    model = onnx.load(path, load_external_data=False)
    tensors = list(model.graph.initializer)
    tensors += [a.t for n in model.graph.node for a in n.attribute if a.HasField("t")]
    return {t.name: {e.key: e.value for e in t.external_data}
            for t in tensors if t.data_location == onnx.TensorProto.EXTERNAL}


@pytest.mark.skipif(os.environ.get("P2O_TEST_LARGE_MODEL") != "1",
                    reason="needs 12 GB: set P2O_TEST_LARGE_MODEL=1")
@pytest.mark.parametrize("optimize_tool", ["polygraphy", "None"])
def test_over_the_limit(tmp_path, optimize_tool):
    x = np.array([0, 1, 12_345, ROWS - 1])
    net = Net(3, ROWS, COLUMNS)
    want = net(paddle.to_tensor(x)).numpy()
    paddle.jit.save(net, str(tmp_path / "model"), input_spec=SPEC)
    del net
    gc.collect()
    source = tmp_path / "model"
    out = tmp_path / "out"
    out.mkdir()
    path = str(out / "large.onnx")
    paddle2onnx.export(f"{source}.json", f"{source}.pdiparams", path,
                       opset_version=14, optimize_tool=optimize_tool)
    assert sorted(os.listdir(out)) == ["large.onnx", "large.onnx.data"]
    assert os.path.getsize(path) < 1_000_000
    tensors = external(path)
    assert len(tensors) == 4
    assert {t["location"] for t in tensors.values()} == {"large.onnx.data"}
    large = [t for t in tensors.values() if int(t["length"]) == ROWS * COLUMNS * 4]
    assert len(large) == 3
    assert all(int(t["offset"]) % 65536 == 0 for t in large)
    onnx.checker.check_model(path, full_check=True)
    np.testing.assert_allclose(run_onnx(path, [x])[0], want, rtol=1e-6)


def test_under_the_limit(tmp_path):
    path = convert(Net(2, 50, 1000), SPEC, tmp_path)
    assert not external(path)
    files = sorted(os.listdir(tmp_path))
    assert files == ["model.json", "model.onnx", "model.pdiparams"]


def test_external_file_must_be_beside_the_graph(tmp_path):
    with pytest.raises(ValueError, match="must be in the directory"):
        convert(Net(1, 5, 1000), SPEC, tmp_path,
                external_file=str(tmp_path / "elsewhere" / "weights"))
