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

#include "paddle2onnx/mapper/tensor/equal_all.h"

namespace paddle2onnx {
REGISTER_PIR_MAPPER(equal_all, EqualAllMapper)

int32_t EqualAllMapper::GetMinOpsetVersion(bool verbose) {
  // Equal on floating-point values.
  Logger(verbose, 11) << RequireOpset(11) << std::endl;
  return 11;
}

// True when x and y have the same shape and the same values. Different shapes
// give false: they are neither broadcast nor an error, and they may only be
// known at run time.
void EqualAllMapper::Opset11() {
  auto x_info = GetInput("x");
  auto y_info = GetInput("y");
  auto out_info = GetOutput("out");

  std::string equal;
  if (x_info[0].Rank() != y_info[0].Rank()) {
    equal = helper_->Constant({}, ONNX_NAMESPACE::TensorProto::BOOL,
                              static_cast<int64_t>(0));
  } else if (x_info[0].Rank() == 0) {
    equal = helper_->MakeNode("Equal", {x_info[0].name, y_info[0].name})
                ->output(0);
  } else {
    auto x_shape = helper_->MakeNode("Shape", {x_info[0].name})->output(0);
    auto y_shape = helper_->MakeNode("Shape", {y_info[0].name})->output(0);
    auto same_shape = helper_->MakeNode("Equal", {x_shape, y_shape})->output(0);

    // Equal refuses two lengths that do not broadcast, so y is brought to the
    // length of x: x's length of zeros is appended, then the rest is cut off.
    // This changes nothing when the shapes are the same, and when they are not
    // the answer is already false.
    auto flat_x = helper_->Reshape(x_info[0].name, {-1});
    auto flat_y = helper_->Reshape(y_info[0].name, {-1});
    auto length = helper_->MakeNode("Shape", {flat_x})->output(0);
    auto zeros = helper_->ConstOfShape(
        length, ONNX_NAMESPACE::TensorProto::INT64, static_cast<int64_t>(0));
    zeros = helper_->AutoCast(zeros, P2ODataType::INT64, y_info[0].dtype);
    auto padded_y = helper_->Concat({flat_y, zeros}, 0);
    auto start = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64,
                                   std::vector<int64_t>{0});
    auto cut_y =
        helper_->MakeNode("Slice", {padded_y, start, length})->output(0);
    auto same_values = helper_->MakeNode("Equal", {flat_x, cut_y})->output(0);

    // The shape's comparison has at least one element, so the reduction never
    // sees an empty tensor.
    auto all = helper_->Concat(
        {helper_->AutoCast(same_shape, P2ODataType::BOOL, P2ODataType::INT32),
         helper_->AutoCast(same_values, P2ODataType::BOOL, P2ODataType::INT32)},
        0);
    auto reduce = helper_->MakeNode("ReduceMin", {all});
    AddAttribute(reduce, "keepdims", static_cast<int64_t>(0));
    equal = helper_->AutoCast(
        reduce->output(0), P2ODataType::INT32, P2ODataType::BOOL);
  }

  // Paddle's shape inference leaves this output's type at float32, although
  // the kernel returns a bool. Whatever reads it here goes by the declared
  // type, so the value is given that type.
  helper_->AutoCast(
      equal, out_info[0].name, P2ODataType::BOOL, out_info[0].dtype);
}

}  // namespace paddle2onnx
