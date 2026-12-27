// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

#include "paddle2onnx/mapper/nn/conv2d_transpose.h"

#include <algorithm>
#include <string>
#include <vector>

namespace paddle2onnx {
REGISTER_MAPPER(conv2d_transpose, Conv2dTransposeMapper)
REGISTER_PIR_MAPPER(conv2d_transpose, Conv2dTransposeMapper)
REGISTER_MAPPER(depthwise_conv2d_transpose, Conv2dTransposeMapper)
REGISTER_PIR_MAPPER(depthwise_conv2d_transpose, Conv2dTransposeMapper)

std::vector<int64_t> Conv2dTransposeMapper::ConstantOutputSize() {
  std::vector<int64_t> size;
  if (IsConstantInput("output_size")) {
    TryGetInputValue("output_size", &size);
  }
  return size;
}

bool Conv2dTransposeMapper::HasOutputSize() {
  // A stride of 1 leaves a single size. With SAME, auto_pad also gives it, but
  // for a dilation, which Paddle then ignores.
  const bool plain = strides_[0] == 1 && strides_[1] == 1 &&
                     (padding_algorithm_ != "SAME" ||
                      (dilations_[0] == 1 && dilations_[1] == 1));
  if (!in_pir_mode || !HasInput("output_size") || plain) {
    return false;
  }
  // An output_size that was not given is an empty constant.
  return !IsConstantInput("output_size") || !ConstantOutputSize().empty();
}

bool Conv2dTransposeMapper::ResolveSamePadding(bool has_output_size) {
  auto size = ConstantOutputSize();
  auto input_shape = GetInput("Input")[0].shape;
  auto kernel_shape = GetInput("Filter")[0].shape;
  if (input_shape[2] <= 0 || input_shape[3] <= 0) return false;
  bool is_auto_pad = dilations_[0] == 1 && dilations_[1] == 1;
  std::vector<int64_t> pads(4);
  for (int i = 0; i < 2; ++i) {
    const int64_t in = input_shape[i + 2], k = kernel_shape[i + 2];
    const int64_t s = strides_[i];
    const int64_t total =
        std::max(((in + s - 1) / s - 1) * s + k - in, static_cast<int64_t>(0));
    pads[i] = total / 2;
    pads[i + 2] = total - total / 2;
    // auto_pad cuts k - s off in two halves, which leaves in * s, and counts
    // the output_padding in. It cuts nothing where that is negative.
    if (has_output_size) {
      is_auto_pad = is_auto_pad && size[i % size.size()] == in * s && k >= s &&
                    pads[i] == (k - s) / 2;
    } else {
      const int64_t extra =
          output_padding_.empty()
              ? 0
              : output_padding_[i % output_padding_.size()];
      is_auto_pad = is_auto_pad &&
                    total == std::max(k - s + extra, static_cast<int64_t>(0));
    }
  }
  if (is_auto_pad) return false;
  paddings_ = pads;
  dilations_ = {1, 1};
  padding_algorithm_ = "EXPLICIT";
  return true;
}

bool Conv2dTransposeMapper::MayMissSamePadding() {
  auto input_shape = GetInput("Input")[0].shape;
  auto kernel_shape = GetInput("Filter")[0].shape;
  if (input_shape[2] > 0 && input_shape[3] > 0) return false;
  if (dilations_[0] != 1 || dilations_[1] != 1) return true;
  const int64_t zero = 0;
  for (int i = 0; i < 2; ++i) {
    const int64_t in = input_shape[i + 2], k = kernel_shape[i + 2];
    const int64_t s = strides_[i];
    const int64_t extra =
        output_padding_.empty()
            ? 0
            : output_padding_[i % output_padding_.size()];
    // Paddle pads k - rest, where rest is what the last stride covers.
    for (int64_t rest = 1; rest <= s; ++rest) {
      if (in > 0 && (in - rest) % s != 0) continue;
      if (std::max(k - rest, zero) != std::max(k - s + extra, zero)) {
        return true;
      }
    }
  }
  return false;
}

std::vector<int64_t> Conv2dTransposeMapper::ExtraOutput() {
  auto size = ConstantOutputSize();
  auto input_shape = GetInput("Input")[0].shape;
  auto kernel_shape = GetInput("Filter")[0].shape;
  if (size.empty() || input_shape[2] <= 0 || input_shape[3] <= 0) {
    return {};
  }
  std::vector<int64_t> extra;
  for (int i = 0; i < 2; ++i) {
    int64_t pads = padding_algorithm_ == "VALID"
                       ? 0
                       : paddings_[i] + paddings_[i + 2];
    int64_t smallest = (input_shape[i + 2] - 1) * strides_[i] - pads +
                       dilations_[i] * (kernel_shape[i + 2] - 1) + 1;
    extra.push_back(size[i % size.size()] - smallest);
  }
  return extra;
}

int32_t Conv2dTransposeMapper::GetMinOpsetVersion(bool verbose) {
  // NHWC is not supported
  if (data_format_ == "NHWC") {
    Error() << "Cannot support NHWC format for operator "
               "conv2d_transpose/depthwise_conv2d_transpose."
            << std::endl;
    return -1;
  }
  if (HasOutputSize()) {
    for (auto& dim : ConstantOutputSize()) {
      if (dim <= 0) {
        Error() << "output_size is " << dim
                << ": it was computed from a dynamic dimension while the "
                   "program was saved. Pass output_size explicitly (from "
                   "paddle.shape)."
                << std::endl;
        return -1;
      }
    }
    if (padding_algorithm_ == "SAME") {
      // Paddle derives the padding from the input's size.
      auto input_shape = GetInput("Input")[0].shape;
      if (input_shape[2] <= 0 || input_shape[3] <= 0 ||
          ConstantOutputSize().empty()) {
        Error() << "output_size together with SAME padding is not supported on "
                   "a dynamic size."
                << std::endl;
        return -1;
      }
      return 7;
    }
    if (ExtraOutput().empty()) {
      Logger(verbose, 10) << "While output_size depends on a dynamic size, "
                          << RequireOpset(10) << std::endl;
      return 10;
    }
  }
  return 7;
}

void Conv2dTransposeMapper::Opset7() {
  bool has_output_size = HasOutputSize();
  if (in_pir_mode && !has_output_size && padding_algorithm_ == "SAME" &&
      MayMissSamePadding()) {
    Warn() << "SAME padding on a dynamic size: the output can differ from "
              "Paddle's. It is too large when the size is not a multiple of "
              "the stride. Export with a fixed size to avoid it."
           << std::endl;
  }
  if (in_pir_mode && padding_algorithm_ == "SAME") {
    // Where auto_pad says it all, there is no output_size left to see to.
    has_output_size = ResolveSamePadding(has_output_size) && has_output_size;
  }
  auto kernel_info = GetInput("Filter");
  auto input_info = GetInput("Input");
  auto output_info = GetOutput("Output");
  auto input = helper_->AutoCast(
      input_info[0].name, input_info[0].dtype, P2ODataType::FP32);
  auto kernel = helper_->AutoCast(
      kernel_info[0].name, kernel_info[0].dtype, P2ODataType::FP32);
  auto node = helper_->MakeNode("ConvTranspose", {input, kernel});
  AddAttribute(node, "dilations", dilations_);
  std::vector<int64_t> kernel_shape = {kernel_info[0].shape[2],
                                       kernel_info[0].shape[3]};
  AddAttribute(node, "kernel_shape", kernel_shape);
  AddAttribute(node, "strides", strides_);
  AddAttribute(node, "group", groups_);
  if (padding_algorithm_ == "SAME") {
    std::string auto_pad = "SAME_UPPER";
    AddAttribute(node, "auto_pad", auto_pad);
  } else if (padding_algorithm_ == "VALID") {
    std::string auto_pad = "VALID";
    AddAttribute(node, "auto_pad", auto_pad);
  } else {
    AddAttribute(node, "pads", paddings_);
  }
  // A stride s gives s output sizes the same input size, and output_size picks
  // one. The rows Paddle then adds are those the end padding cuts off, as with
  // ONNX's output_padding. When their number is not known, compute them all and
  // keep output_size of them.
  std::string output = node->output(0);
  if (has_output_size) {
    auto extra = ExtraOutput();
    if (extra.empty()) {
      AddAttribute(node,
                   "output_padding",
                   std::vector<int64_t>{strides_[0] - 1, strides_[1] - 1});
      auto size = ConstantOutputSize();
      std::string ends;
      if (size.empty()) {
        ends = helper_->ConcatIndices(GetInput("output_size"));
      } else {
        size.resize(2, size[0]);
        ends = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64, size);
      }
      auto starts = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64,
                                      std::vector<int64_t>{0, 0});
      auto axes = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64,
                                    std::vector<int64_t>{2, 3});
      output =
          helper_->MakeNode("Slice", {output, starts, ends, axes})->output(0);
    } else if (extra[0] != 0 || extra[1] != 0) {
      AddAttribute(node, "output_padding", extra);
    }
  } else if (output_padding_.size() > 0) {
    AddAttribute(node, "output_padding", output_padding_);
  }
  helper_->AutoCast(output,
                    output_info[0].name,
                    P2ODataType::FP32,
                    output_info[0].dtype);
}

}  // namespace paddle2onnx
