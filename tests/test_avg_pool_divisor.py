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
"""The divisor of Paddle's average pool, mostly on sizes known at run time.

With exclusive=False Paddle divides by the window clipped to the explicit
padding, so the overflow that ceil_mode adds is never counted. On the far side
it clips at the input plus the *leading* padding, whatever the trailing one is.
"""

import numpy as np
import paddle
import pytest
from program_parity import check, convert, run_onnx

# The last window is partial on some of these and whole on others.
SIZES = [(8, 8), (9, 9), (9, 12), (7, 10), (11, 8), (12, 15)]

# pool_exact.h's static form pads with ones and takes them out again, in
# float32: the tolerance test_pool_paddle_semantics.py holds it to.
EXACT_FORM = 1e-5


class Pool(paddle.nn.Layer):
    def __init__(self, rank, *args, **kwargs):
        super().__init__()
        self.pool = getattr(paddle.nn.functional, f"avg_pool{rank}d")
        self.args, self.kwargs = args, kwargs

    def forward(self, x):
        return self.pool(x, *self.args, **self.kwargs)


def images(depth=(), dtype="float32"):
    rng = np.random.RandomState(0)
    return [[(rng.rand(2, 3, *depth, *s) + 1).astype(dtype)] for s in SIZES]


def spec(*shape, dtype="float32"):
    return [paddle.static.InputSpec(list(shape), dtype, "x0")]


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize(
    "kernel,stride,pad",
    [(2, 2, 0), (3, 2, 0), (3, 1, 0), ((2, 3), (2, 1), 0), (3, 3, 0)])
def test_no_padding(tmp_path, kernel, stride, pad, exclusive, optimize_tool):
    first, *others = images()
    check(Pool(2, kernel, stride, pad, ceil_mode=True, exclusive=exclusive),
          first, tmp_path, spec(-1, 3, -1, -1), others=others, atol=5e-7,
          optimize_tool=optimize_tool)


@pytest.mark.parametrize("optimize_tool", ["None", "polygraphy"])
@pytest.mark.parametrize("opset", [10, 11, 13, 14, 16])
@pytest.mark.parametrize(
    "kernel,stride,pad",
    [(3, 2, 1), (5, 2, 2), (3, 3, 1), ((2, 3), (2, 2), (0, 1))])
def test_padding(tmp_path, kernel, stride, pad, opset, optimize_tool):
    first, *others = images()
    check(Pool(2, kernel, stride, pad, ceil_mode=True, exclusive=False),
          first, tmp_path, spec(-1, 3, -1, -1), opset=opset, others=others,
          atol=5e-7, optimize_tool=optimize_tool)


@pytest.mark.parametrize("shape", [(-1, 3, 9, -1), (-1, 3, -1, 9)])
def test_one_dynamic_side(tmp_path, shape):
    rng = np.random.RandomState(0)
    feeds = [[rng.rand(1, 3, *(9 if d == 9 else n for d in shape[2:]))
              .astype("float32")] for n in (8, 9, 11)]
    check(Pool(2, 2, 2, 0, ceil_mode=True, exclusive=False), feeds[0], tmp_path,
          spec(*shape), others=feeds[1:], atol=5e-7)


@pytest.mark.parametrize("pad", [0, 1])
def test_double(tmp_path, pad):
    first, *others = images(dtype="float64")
    check(Pool(2, 3, 2, pad, ceil_mode=True, exclusive=False), first, tmp_path,
          spec(-1, 3, -1, -1, dtype="float64"), others=others, atol=5e-7)


@pytest.mark.parametrize("kernel,stride,pad", [(2, 2, 0), (3, 2, 1), (3, 3, 1)])
def test_3d(tmp_path, kernel, stride, pad):
    first, *others = images(depth=(7,))
    check(Pool(3, kernel, stride, pad, ceil_mode=True, exclusive=False), first,
          tmp_path, spec(-1, 3, -1, -1, -1), others=others, atol=5e-7)


@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "kernel,stride,pad",
    [(4, 3, [1, 0, 2, 1]), (4, 3, [0, 1, 1, 2]), (3, 2, [0, 2, 2, 0]),
     (3, 1, [1, 2, 0, 1])])
def test_uneven_padding_static(tmp_path, kernel, stride, pad, size, ceil_mode):
    x = np.random.RandomState(0).rand(2, 3, *size).astype("float32") + 1
    check(Pool(2, kernel, stride, pad, ceil_mode=ceil_mode, exclusive=False),
          [x], tmp_path, spec(*x.shape), atol=EXACT_FORM)


def test_uneven_padding_static_3d(tmp_path):
    x = np.random.RandomState(0).rand(1, 2, 7, 8, 9).astype("float32") + 1
    check(Pool(3, 3, 2, [0, 1, 1, 0, 0, 2], exclusive=False), [x], tmp_path,
          spec(*x.shape), atol=EXACT_FORM)


def test_uneven_padding_that_no_window_reaches(tmp_path):
    """More padding in front than behind never shortens a floor window."""
    first, *others = images()
    check(Pool(2, 3, 2, [2, 1, 1, 0], exclusive=False), first, tmp_path,
          spec(-1, 3, -1, -1), others=others, atol=5e-7)


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize(
    "stride,pad,ceil_mode,reason",
    [(3, 0, True, "stride is above the kernel"),
     (2, (0, 1), False, "padding differs between the two sides"),
     (2, (1, 0), True, "padding differs between the two sides")])
def test_refusals(tmp_path, capfd, rank, stride, pad, ceil_mode, reason):
    if pad:
        pad = [0, 0] * (rank - 1) + list(pad)
    with pytest.raises(Exception):
        convert(Pool(rank, 2, stride, pad, ceil_mode=ceil_mode,
                     exclusive=False), spec(-1, 3, *[-1] * rank), tmp_path)
    out = capfd.readouterr()
    assert reason in out.out + out.err


SAME = [(k, s) for k in range(1, 6) for s in range(1, 5)]


def is_same_right(kernel, stride, ceil_mode):
    """Whether auto_pad says what Paddle does, at every size."""
    totals = [kernel - stride + rest for rest in range(stride)]
    return all(t % 2 == 0 if t >= 0 else t == -1 and not ceil_mode for t in totals)


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("kernel,stride", SAME)
def test_same_padding_static(tmp_path, kernel, stride, ceil_mode, exclusive):
    for size in [(9, 8), (7, 10), (3, 4)]:
        folder = tmp_path / str(size[0])
        folder.mkdir()
        x = np.random.RandomState(0).rand(2, 3, *size).astype("float32") + 1
        check(Pool(2, kernel, stride, "SAME", ceil_mode=ceil_mode,
                   exclusive=exclusive), [x], folder, spec(*x.shape), atol=EXACT_FORM)


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("kernel,stride", [(2, 1), (3, 2), (1, 3), (3, 1)])
def test_same_padding_static_3d(tmp_path, kernel, stride, exclusive):
    x = np.random.RandomState(0).rand(1, 2, 7, 8, 9).astype("float32") + 1
    check(Pool(3, kernel, stride, "SAME", exclusive=exclusive), [x], tmp_path,
          spec(*x.shape), atol=EXACT_FORM)


@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("kernel,stride", SAME)
def test_same_padding_dynamic(tmp_path, capfd, kernel, stride, ceil_mode):
    """Converted where it is right at every size, refused elsewhere."""
    net = Pool(2, kernel, stride, "SAME", ceil_mode=ceil_mode, exclusive=False)
    first, *others = images()
    if is_same_right(kernel, stride, ceil_mode):
        check(net, first, tmp_path, spec(-1, 3, -1, -1), others=others, atol=1e-6)
        return
    with pytest.raises(Exception):
        convert(net, spec(-1, 3, -1, -1), tmp_path)
    out = capfd.readouterr()
    assert "exclusive=False and SAME padding is not supported" in out.out + out.err


def test_same_padding_dynamic_3d(tmp_path, capfd):
    first, *others = images(depth=(7,))
    check(Pool(3, 3, 1, "SAME", exclusive=False), first, tmp_path,
          spec(-1, 3, -1, -1, -1), others=others, atol=1e-6)
    with pytest.raises(Exception):
        convert(Pool(3, 2, 1, "SAME", exclusive=False),
                spec(-1, 3, -1, -1, -1), tmp_path)


@pytest.mark.parametrize("pool", ["avg_pool", "max_pool"])
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize(
    "kernel,stride,pad,short",
    [(2, 2, 1, True), (3, 3, 1, True), (2, 3, 0, True), (2, 3, 1, True),
     (2, 2, 0, False), (3, 2, 1, False), (3, 2, 0, False), (3, 1, 1, False)])
def test_warning_of_a_lost_window(tmp_path, capfd, pool, rank, kernel, stride,
                                  pad, short):
    """It is given exactly when the output is short at one of the sizes."""

    class Net(paddle.nn.Layer):
        def forward(self, x):
            return getattr(paddle.nn.functional, f"{pool}{rank}d")(
                x, kernel, stride, pad, ceil_mode=True)

    path = convert(Net(), spec(-1, 3, *[-1] * rank), tmp_path)
    out = capfd.readouterr()
    warned = [line for line in (out.out + out.err).splitlines()
              if "one row or column short" in line]
    assert all(f"pool{rank}d" in line for line in warned)
    differs = False
    for n in range(5, 12):
        x = np.random.RandomState(0).rand(1, 3, *[n] * rank).astype("float32")
        want = Net()(paddle.to_tensor(x)).numpy()
        differs = differs or run_onnx(path, [x])[0].shape != want.shape
    assert differs == short
    assert bool(warned) == short


class SamePool(paddle.nn.Layer):
    def __init__(self, pool, *args, **options):
        super().__init__()
        self.pool, self.args, self.options = pool, args, options

    def forward(self, x):
        pool = getattr(paddle.nn.functional, self.pool)
        return pool(x, *self.args, "SAME", **self.options)


@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("kernel,stride", SAME)
@pytest.mark.parametrize("pool", ["max_pool2d", "max_pool3d"])
def test_same_max_pool_static(tmp_path, pool, kernel, stride, ceil_mode):
    depth = [6] if pool == "max_pool3d" else []
    for size in [(9, 8), (7, 10), (3, 4)]:
        folder = tmp_path / str(size[0])
        folder.mkdir()
        x = np.random.RandomState(0).rand(2, 3, *depth, *size).astype("float32") - 2
        check(SamePool(pool, kernel, stride, ceil_mode=ceil_mode), [x], folder,
              spec(*x.shape))


@pytest.mark.parametrize("kernel,stride", [(3, 1), (5, 2), (3, 2), (2, 1)])
@pytest.mark.parametrize("height", [1, 2, 3, 4])
@pytest.mark.parametrize("pool,options", [
    ("max_pool2d", {}), ("avg_pool2d", {"exclusive": True}),
    ("max_pool3d", {}), ("avg_pool3d", {"exclusive": True}),
    ("avg_pool2d", {"exclusive": False})])
def test_same_padding_of_a_side_smaller_than_the_kernel(
        tmp_path, capfd, pool, options, height, kernel, stride):
    """That side is fixed, the others are not."""
    sides = 2 if pool.endswith("3d") else 1
    feeds = [[np.random.RandomState(n).rand(2, 3, height, *[n] * sides)
              .astype("float32") - 2] for n in range(5, 10)]
    net = SamePool(pool, kernel, stride, **options)
    specs = spec(-1, 3, height, *[-1] * sides)
    totals = [kernel - stride + r for r in {-height % stride, *range(stride)}]
    if options.get("exclusive") is False and any(t % 2 for t in totals):
        with pytest.raises(Exception):
            convert(net, specs, tmp_path)
        return
    check(net, feeds[0], tmp_path, specs, others=feeds[1:], atol=1e-6)
