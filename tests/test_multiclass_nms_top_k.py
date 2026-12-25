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
"""nms_top_k limits the candidates of a class *before* NMS, as in Paddle.

The boxes sit in heaps: the best-scored ones all overlap, so a converter that
only caps what NMS returns reaches past the cut and returns boxes Paddle never
considered.
"""

import os

import numpy as np
import onnx
import onnxruntime as ort
import paddle
import paddle2onnx
import pytest


class Net(paddle.nn.Layer):
    def __init__(self, top_k, normalized, background, lod, threshold):
        super().__init__()
        self.args = (threshold, top_k, 100, 0.5, normalized, 1.0, background)
        self.lod = lod

    def forward(self, boxes, scores):
        num = paddle.full([1], boxes.shape[0], "int32") if self.lod else None
        out, _, count = paddle._C_ops.multiclass_nms3(
            boxes, scores, num, *self.args)
        return out, count


def heaps(num_boxes, classes, seed=0):
    """Heaps of ten near-identical boxes; scores fall from heap to heap."""
    rng = np.random.RandomState(seed)
    heap = np.arange(num_boxes) // 10
    x, y = (heap % 20) * 30.0, (heap // 20) * 30.0
    boxes = np.stack([x, y, x + 20, y + 20], 1)
    boxes = boxes + rng.uniform(0, 0.5, boxes.shape)
    scores = np.stack([
        np.linspace(0.95, 0.10, num_boxes)[
            (np.arange(num_boxes) + 10 * c) % num_boxes]
        for c in range(classes)
    ])
    return boxes.astype("float32"), scores.astype("float32")


def convert(net, specs, path, opset):
    net.eval()
    paddle.jit.save(net, path, input_spec=specs)
    paddle2onnx.export(path + ".json", path + ".pdiparams", path + ".onnx",
                       opset_version=opset, enable_onnx_checker=True)
    return path + ".onnx"


def run(tmp_path, top_k, num_boxes=200, declared=None, normalized=True,
        background=-1, lod=False, opset=14, scores=None,
        boxes=None, threshold=0.05):
    heap_boxes, falling = heaps(num_boxes, 3)
    boxes = heap_boxes if boxes is None else boxes
    scores = falling if scores is None else scores
    m = -1 if declared == "dynamic" else num_boxes
    if lod:
        boxes = np.repeat(boxes[:, None], 3, 1)
        scores = scores.T
        shapes = [m, 3, 4], [m, 3]
    else:
        boxes, scores = boxes[None], scores[None]
        shapes = [1, m, 4], [1, 3, m]
    net = Net(top_k, normalized, background, lod, threshold)
    want = net(paddle.to_tensor(boxes), paddle.to_tensor(scores))[0].numpy()
    specs = [paddle.static.InputSpec(s, "float32", n)
             for s, n in zip(shapes, ("boxes", "scores"))]
    path = convert(net, specs, os.path.join(str(tmp_path), "nms"), opset)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feed = dict(zip([i.name for i in sess.get_inputs()], (boxes, scores)))
    return want, sess.run(None, feed)[0], path


def assert_same(want, got):
    assert got.shape == want.shape
    order = lambda a: a[np.lexsort((a[:, 3], a[:, 2], -a[:, 1], a[:, 0]))]
    np.testing.assert_allclose(order(got), order(want), atol=1e-5)


@pytest.mark.parametrize("lod", [False, True])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("declared", ["static", "dynamic"])
def test_cut_before_nms(tmp_path, lod, normalized, declared):
    want, got, _ = run(tmp_path, 40, declared=declared,
                       normalized=normalized, lod=lod)
    assert len(want) == 12  # 4 heaps of 10 candidates, 3 classes
    assert_same(want, got)


@pytest.mark.parametrize("lod", [False, True])
@pytest.mark.parametrize("threshold", [0.05, -1.0])
def test_exactly_top_k_boxes_when_none_overlap(tmp_path, lod, threshold):
    """No box suppresses another, so the count is the cut itself. With all
    scores negative, a box cut away must rank below them, not at 0."""
    i = np.arange(60)
    x, y = (i % 10) * 30.0, (i // 10) * 30.0
    boxes = np.stack([x, y, x + 20, y + 20], 1).astype("float32")
    _, scores = heaps(60, 3)
    scores = scores if threshold > 0 else scores - 0.96
    want, got, _ = run(tmp_path, 7, num_boxes=60, boxes=boxes, lod=lod,
                       scores=scores, threshold=threshold)
    assert len(want) == 21
    assert_same(want, got)


def test_background_class(tmp_path):
    want, got, _ = run(tmp_path, 40, background=1)
    assert len(want) == 8
    assert_same(want, got)


@pytest.mark.parametrize("opset", [11, 12, 13, 18])
@pytest.mark.parametrize("declared", ["static", "dynamic"])
def test_opsets(tmp_path, opset, declared):
    want, got, _ = run(tmp_path, 40, opset=opset, declared=declared)
    assert_same(want, got)


@pytest.mark.parametrize("lod", [False, True])
def test_ties_and_scores_at_the_threshold(tmp_path, lod):
    """Tied scores straddle the cut (the lower box index wins); a score equal
    to the threshold is not a candidate."""
    scores = np.full((3, 200), 0.5, "float32")
    scores[1, :35] = 0.9
    scores[2] = 0.05
    scores[2, 100:130] = 0.3
    want, got, _ = run(tmp_path, 40, declared="dynamic", lod=lod,
                       scores=scores)
    assert len(want) == 4 + 4 + 3
    assert_same(want, got)


def test_fewer_boxes_than_top_k_dynamic(tmp_path):
    want, got, _ = run(tmp_path, 1000, declared="dynamic")
    assert len(want) == 60
    assert_same(want, got)


def test_graph_untouched_when_the_cut_is_idle(tmp_path):
    want, got, path = run(tmp_path, 200)
    assert_same(want, got)
    ops = [n.op_type for n in onnx.load(path).graph.node]
    assert "ScatterElements" not in ops
