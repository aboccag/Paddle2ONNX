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
#include "paddle2onnx/mapper/tensor/scale.h"

#include <vector>

#include "paddle2onnx/mapper/tensor/scalar_rank.h"

namespace paddle2onnx {
REGISTER_PIR_MAPPER(scale, ScaleMapper)

void ScaleMapper::Opset7() {
  auto input_info = GetInput("X");
  auto output_info = GetOutput("Out");
  auto scale_info = GetInput("ScaleTensor");
  auto input = helper_->AutoCast(
      input_info[0].name, input_info[0].dtype, P2ODataType::FP32);
  auto cast_scale = [&]() {
    auto scale = helper_->AutoCast(
        scale_info[0].name, scale_info[0].dtype, P2ODataType::FP32);
    // Paddle holds the factor in a tensor of shape [1], which would make a 0-D
    // input 1-D: a loop counter then changes rank inside its loop.
    if (input_info[0].Rank() == 0 && scale_info[0].Rank() == 1 && in_pir_mode &&
        IsScalarRankSeen(*pir_parser_, pir_op_idx_, if_in_cf_block)) {
      scale = helper_->Squeeze(scale, {0});
    }
    return scale;
  };
  std::string out = input;
  if (bias_after_scale_) {
    auto scale = cast_scale();
    out = helper_->MakeNode("Mul", {out, scale})->output(0);
    auto bias =
        helper_->Constant({}, ONNX_NAMESPACE::TensorProto::FLOAT, bias_);
    out = helper_->MakeNode("Add", {out, bias})->output(0);
  } else {
    auto bias =
        helper_->Constant({}, ONNX_NAMESPACE::TensorProto::FLOAT, bias_);
    out = helper_->MakeNode("Add", {out, bias})->output(0);
    auto scale = cast_scale();
    out = helper_->MakeNode("Mul", {out, scale})->output(0);
  }
  helper_->AutoCast(
      out, output_info[0].name, P2ODataType::FP32, output_info[0].dtype);
}
}  // namespace paddle2onnx
