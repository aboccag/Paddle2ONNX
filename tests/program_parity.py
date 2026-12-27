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
"""Save a small program, convert it, and hold onnxruntime to Paddle's result."""

import os

import numpy as np
import onnx
import onnxruntime as ort
import paddle
import paddle2onnx


def convert(net, specs, tmp_path, opset=14, **options):
    net.eval()
    path = os.path.join(str(tmp_path), "model")
    paddle.jit.save(net, path, input_spec=specs)
    params = path + ".pdiparams"
    paddle2onnx.export(
        path + ".json",
        params if os.path.exists(params) else "",
        path + ".onnx",
        opset_version=opset,
        **options,
    )
    return path + ".onnx"


def dynamic(arrays):
    """An input spec that gives away the ranks and the dtypes only."""
    return [
        paddle.static.InputSpec([-1] * a.ndim, str(a.dtype), f"x{i}")
        for i, a in enumerate(arrays)
    ]


def static(arrays):
    return [
        paddle.static.InputSpec(list(a.shape), str(a.dtype), f"x{i}")
        for i, a in enumerate(arrays)
    ]


def run_onnx(path, arrays):
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    feed = {n: arrays[int(n[1:])] for n in names}
    return session.run(None, feed)


def check(net, arrays, tmp_path, specs=None, opset=14, others=(), atol=0,
          same_dtype=True, **options):
    """Convert once, then compare on `arrays` and on every set of `others`."""
    path = convert(net, specs or dynamic(arrays), tmp_path, opset, **options)
    versions = [o.version for o in onnx.load(path).opset_import if not o.domain]
    assert versions == [opset]
    for feed in (arrays, *others):
        want = net(*[paddle.to_tensor(a) for a in feed])
        want = want if isinstance(want, (list, tuple)) else [want]
        got = run_onnx(path, feed)
        assert len(got) == len(want)
        for w, g in zip(want, got):
            w = w.numpy()
            assert g.shape == w.shape
            if same_dtype:
                assert g.dtype == w.dtype
            np.testing.assert_allclose(g, w, rtol=0, atol=atol)
    return path
