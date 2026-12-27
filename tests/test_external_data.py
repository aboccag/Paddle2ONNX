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

import errno
import gc
import os
import tempfile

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


class Small(paddle.nn.Layer):
    """Weights of several types, one below the size that leaves the graph."""

    def __init__(self, seed=0):
        super().__init__()
        rng = np.random.RandomState(seed)
        for name, shape, dtype in (("a", [40, 30], "float32"), ("b", [30, 7], "float32"),
                                   ("c", [40, 7], "float64"), ("d", [7], "float32")):
            self.register_buffer(name, paddle.to_tensor(rng.rand(*shape).astype(dtype)))

    def forward(self, x):
        y = paddle.matmul(paddle.gather(self.a, x), self.b) + self.d
        return y.astype("float64") + paddle.gather(self.c, x)


X = np.array([0, 39, 7])


@pytest.fixture
def over_the_limit(monkeypatch):
    monkeypatch.setenv("P2O_TEST_EXTERNAL_DATA_THRESHOLD", "1000")


@pytest.fixture
def source(tmp_path):
    """convert(save_file, seed, ...) of a net saved once per seed."""
    folder = tmp_path / "source"
    folder.mkdir()
    (tmp_path / "out").mkdir()

    def export(save_file, seed=0, **options):
        base = str(folder / f"net{seed}")
        if not os.path.exists(base + ".json"):
            net = Small(seed)
            net.eval()
            paddle.jit.save(net, base, input_spec=SPEC)
        options.setdefault("optimize_tool", "None")
        paddle2onnx.export(base + ".json", base + ".pdiparams", str(save_file),
                           opset_version=14, **options)

    return export


def is_net(path, seed):
    want = Small(seed)(paddle.to_tensor(X)).numpy()
    return np.allclose(run_onnx(str(path), [X])[0], want, rtol=1e-6)


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy", "onnxoptimizer"])
def test_writer(tmp_path, source, over_the_limit, optimize_tool):
    out = tmp_path / "out"
    source(out / "a.onnx", optimize_tool=optimize_tool)
    assert sorted(os.listdir(out)) == ["a.onnx", "a.onnx.data"]
    tensors = external(str(out / "a.onnx"))
    assert len(tensors) == 3
    assert {t["location"] for t in tensors.values()} == {"a.onnx.data"}
    assert all(int(t["offset"]) % 64 == 0 for t in tensors.values())
    onnx.checker.check_model(str(out / "a.onnx"), full_check=True)
    assert is_net(out / "a.onnx", 0)


def test_threshold_only_lowers_the_limit(tmp_path, source, monkeypatch):
    for value in ("0", "-5", "text", "99999999999999"):
        monkeypatch.setenv("P2O_TEST_EXTERNAL_DATA_THRESHOLD", value)
        source(tmp_path / "out" / "a.onnx")
        assert os.listdir(tmp_path / "out") == ["a.onnx"]


@pytest.mark.parametrize("limit", ["1000", "0"])
def test_external_file_names(tmp_path, source, monkeypatch, limit):
    """A bare name and a symlinked directory, from another working directory."""
    monkeypatch.setenv("P2O_TEST_EXTERNAL_DATA_THRESHOLD", limit)
    out, link = tmp_path / "out", tmp_path / "link"
    link.symlink_to(out)
    monkeypatch.chdir(tmp_path)
    for name in ("w.bin", str(out / "w.bin"), str(link / "w.bin"), "out/w.bin",
                 "./link/w.bin"):
        for folder in (out, link):
            source(folder / "a.onnx", external_file=name)
            assert is_net(out / "a.onnx", 0)
            files = ["a.onnx", "w.bin"] if limit == "1000" else ["a.onnx"]
            assert sorted(os.listdir(out)) == files
            for file in files:
                os.remove(out / file)


@pytest.mark.parametrize("name,reason", [
    ("elsewhere/w.bin", "must be in the directory"),
    ("/w.bin", "must be in the directory"),
    ("../w.bin", "must be in the directory"),
    ("a.onnx", "other than"),
    ("out/a.onnx", "other than"),
])
def test_external_file_refused(tmp_path, source, monkeypatch, name, reason):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=reason):
        source(tmp_path / "out" / "a.onnx", external_file=name)
    assert os.listdir(tmp_path / "out") == []


def test_stale_data_is_removed(tmp_path, source, monkeypatch):
    out = tmp_path / "out"
    limit = "P2O_TEST_EXTERNAL_DATA_THRESHOLD"
    monkeypatch.setenv(limit, "1000")
    source(out / "a.onnx")
    source(out / "b.onnx")
    source(out / "a.onnx", external_file="w.bin")
    assert sorted(os.listdir(out)) == ["a.onnx", "b.onnx", "b.onnx.data", "w.bin"]
    source(out / "a.onnx")
    monkeypatch.delenv(limit)
    source(out / "a.onnx", 1)
    # w.bin has a name of its own: it can be another model's.
    assert sorted(os.listdir(out)) == ["a.onnx", "b.onnx", "b.onnx.data", "w.bin"]
    assert is_net(out / "a.onnx", 1) and is_net(out / "b.onnx", 0)


def test_data_of_something_else_is_kept(tmp_path, source):
    out = tmp_path / "out"
    (out / "a.onnx.data").write_text("mine")
    source(out / "a.onnx")  # there was no model
    source(out / "a.onnx")  # there is one, which does not use it
    (out / "a.onnx").write_text("not a model")
    source(out / "a.onnx")
    assert (out / "a.onnx.data").read_text() == "mine"


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("failing", range(4))
def test_a_failed_write_leaves_the_old_model(tmp_path, source, over_the_limit,
                                             monkeypatch, before, failing):
    out = tmp_path / "out"
    if before:
        source(out / "a.onnx", 0)
    files = sorted(os.listdir(out))
    replace, calls = os.replace, []

    def flaky(a, b):
        calls.append(b)
        if len(calls) == failing + 1:
            raise OSError("disk trouble")
        replace(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    if not before and failing > 1:
        source(out / "a.onnx", 1)  # two files to place, none to put aside
        assert len(calls) == 2
        return
    with pytest.raises(OSError, match="disk trouble"):
        source(out / "a.onnx", 1)
    monkeypatch.undo()
    assert sorted(os.listdir(out)) == files
    assert not before or is_net(out / "a.onnx", 0)


def test_a_target_that_cannot_be_written(tmp_path, source, over_the_limit):
    out = tmp_path / "out"
    source(out / "a.onnx", 0)
    data = (out / "a.onnx.data").read_bytes()
    os.remove(out / "a.onnx")
    (out / "a.onnx").mkdir()
    with pytest.raises(PermissionError):
        source(out / "a.onnx", 1)
    assert (out / "a.onnx.data").read_bytes() == data
    assert sorted(os.listdir(out)) == ["a.onnx", "a.onnx.data"]


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy", "onnxoptimizer"])
@pytest.mark.parametrize("external_before", [False, True])
def test_a_failed_write_of_a_small_model(tmp_path, source, monkeypatch,
                                         external_before, optimize_tool):
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        if external_before:
            patch.setenv("P2O_TEST_EXTERNAL_DATA_THRESHOLD", "1000")
        source(out / "a.onnx", 0)
    source(out / "b.onnx", 1)
    os.remove(out / "b.onnx")
    files = {f: (out / f).read_bytes() for f in os.listdir(out)}

    def full_disk(path, *args, **kwargs):
        with open(path, "wb") as f:
            f.write(b"half")
        raise OSError("disk full")

    real = open
    def flaky(path, mode="r", *args, **kwargs):
        if "w" in mode and str(path).endswith(".onnx"):
            full_disk(path)
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(paddle2onnx.convert, "open", flaky, raising=False)
    monkeypatch.setattr(onnx, "save", lambda model, path: full_disk(path))
    for name in ("a.onnx", "b.onnx"):
        with pytest.raises(OSError, match="disk full"):
            source(out / name, 1, optimize_tool=optimize_tool)
    assert {f: (out / f).read_bytes() for f in os.listdir(out)} == files
    monkeypatch.undo()
    assert is_net(out / "a.onnx", 0)


def test_a_small_model_keeps_the_link_and_the_mode(tmp_path, source):
    out = tmp_path / "out"
    source(out / "real.onnx", 0)
    os.chmod(out / "real.onnx", 0o600)
    (out / "a.onnx").symlink_to("real.onnx")
    source(out / "a.onnx", 1)
    assert (out / "a.onnx").is_symlink()
    assert (out / "real.onnx").stat().st_mode & 0o777 == 0o600
    assert is_net(out / "real.onnx", 1)


@pytest.mark.parametrize("optimize_tool", ["None", "onnxoptimizer"])
@pytest.mark.parametrize("where,code", [
    ("replace", errno.EBUSY), ("mkdtemp", errno.EROFS), ("mkdtemp", errno.EACCES)])
def test_a_small_model_that_cannot_be_replaced(tmp_path, source, monkeypatch, where,
                                               code, optimize_tool):
    """A file mounted on its own, or in a directory that is read-only."""
    out = tmp_path / "out"
    source(out / "a.onnx", 0)
    inode = os.stat(out / "a.onnx").st_ino
    mkdtemp = tempfile.mkdtemp

    def refuse(*args, **kwargs):
        raise OSError(code, os.strerror(code))

    def refuse_there(*args, **kwargs):
        if str(kwargs.get("dir")) == str(out):
            refuse()
        return mkdtemp(*args, **kwargs)

    if where == "replace":
        monkeypatch.setattr(os, "replace", refuse)
    else:
        monkeypatch.setattr(tempfile, "mkdtemp", refuse_there)
    source(out / "a.onnx", 1, optimize_tool=optimize_tool)
    monkeypatch.undo()
    assert os.stat(out / "a.onnx").st_ino == inode
    assert is_net(out / "a.onnx", 1)
    assert os.listdir(out) == ["a.onnx"]
