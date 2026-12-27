// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "paddle2onnx/mapper/nn/unpool.h"

namespace paddle2onnx {
REGISTER_PIR_MAPPER(unpool, UnpoolMapper)

std::vector<int64_t> UnpoolMapper::ConstantOutputSize() {
  std::vector<int64_t> size;
  if (IsConstantInput("output_size")) {
    TryGetInputValue("output_size", &size);
  }
  return size;
}

int32_t UnpoolMapper::GetMinOpsetVersion(bool verbose) {
  for (auto& dim : ConstantOutputSize()) {
    // Without an output_size, paddle.nn.functional.max_unpool2d computes one
    // in Python from x.shape, where a dynamic dimension reads -1. What is
    // saved is then a constant that belongs to no input, and Paddle cannot run
    // the program either.
    if (dim <= 0) {
      Error() << "output_size is " << dim
              << ": it was computed from a dynamic dimension while the program "
                 "was saved. Pass output_size explicitly (from paddle.shape)."
              << std::endl;
      return -1;
    }
  }
  Logger(verbose, 11) << RequireOpset(11) << std::endl;
  return 11;
}

// Paddle writes x[n, c, i] at position indices[n, c, i] of the flattened H x W
// output plane of the same n and c, over zeros. ONNX's MaxUnpool counts its
// indices over the whole N x C x H x W tensor, so the plane is scattered here
// instead, which needs no rewriting of the indices.
void UnpoolMapper::Opset11() {
  auto x_info = GetInput("x");
  auto indices_info = GetInput("indices");
  auto out_info = GetOutput("out");

  if (ksize_ != strides_) {
    Warn() << "The pooling windows overlap or leave gaps (kernel != stride). "
              "If two values are sent to one position Paddle keeps the last; "
              "ONNX leaves the choice to the runtime (onnxruntime on CPU keeps "
              "the last)."
           << std::endl;
  }

  std::string plane;
  auto constant_size = ConstantOutputSize();
  if (constant_size.empty()) {
    plane = helper_->ConcatIndices(GetInput("output_size"));
  } else {
    plane = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64,
                              constant_size);
  }
  // Without axes ReduceProd reduces everything, and has the same form in every
  // opset. It keeps the axis, so this is a 1-D tensor of one element.
  auto plane_size = helper_->MakeNode("ReduceProd", {plane})->output(0);

  auto x_shape = helper_->MakeNode("Shape", {x_info[0].name})->output(0);
  auto batch_channel = helper_->Slice(x_shape, {0}, {0}, {2});
  auto flat_shape = helper_->Concat({batch_channel, plane_size}, 0);
  auto zeros = helper_->ConstOfShape(
      flat_shape, GetOnnxDtype(x_info[0].dtype), static_cast<float>(0));

  auto indices = helper_->AutoCast(
      indices_info[0].name, indices_info[0].dtype, P2ODataType::INT64);
  auto flat_indices = helper_->Reshape(indices, {0, 0, -1});
  auto flat_x = helper_->Reshape(x_info[0].name, {0, 0, -1});
  auto scatter =
      helper_->MakeNode("ScatterElements", {zeros, flat_indices, flat_x});
  AddAttribute(scatter, "axis", static_cast<int64_t>(2));

  auto out_shape = helper_->Concat({batch_channel, plane}, 0);
  helper_->MakeNode(
      "Reshape", {scatter->output(0), out_shape}, {out_info[0].name});
}

}  // namespace paddle2onnx
