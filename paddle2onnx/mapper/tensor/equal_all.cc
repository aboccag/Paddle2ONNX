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

  // Equal refuses two lengths that do not broadcast, and broadcasts those that
  // do. So y is brought to the length of x: as many zeros are appended, then
  // the rest is cut off. This changes nothing when the lengths are the same;
  // when they are not, some other comparison below is already false.
  auto same = [this](const std::string& x, std::string y, int32_t dtype) {
    auto length = helper_->MakeNode("Shape", {x})->output(0);
    auto zeros = helper_->ConstOfShape(
        length, ONNX_NAMESPACE::TensorProto::INT64, static_cast<int64_t>(0));
    zeros = helper_->AutoCast(zeros, P2ODataType::INT64, dtype);
    y = helper_->Concat({y, zeros}, 0);
    auto start = helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64,
                                   std::vector<int64_t>{0});
    y = helper_->MakeNode("Slice", {y, start, length})->output(0);
    auto equal = helper_->MakeNode("Equal", {x, y})->output(0);
    return helper_->AutoCast(equal, P2ODataType::BOOL, P2ODataType::INT32);
  };

  // The ranks are compared at run time as well: the declared one is too high
  // after a squeeze() without axes, which keeps every dynamic dimension.
  auto x_shape = helper_->MakeNode("Shape", {x_info[0].name})->output(0);
  auto y_shape = helper_->MakeNode("Shape", {y_info[0].name})->output(0);
  auto x_rank = helper_->MakeNode("Shape", {x_shape})->output(0);
  auto y_rank = helper_->MakeNode("Shape", {y_shape})->output(0);
  auto same_rank = helper_->MakeNode("Equal", {x_rank, y_rank})->output(0);

  // The rank's comparison has one element, so the reduction never sees an
  // empty tensor.
  auto all = helper_->Concat(
      {helper_->AutoCast(same_rank, P2ODataType::BOOL, P2ODataType::INT32),
       same(x_shape, y_shape, P2ODataType::INT64),
       same(helper_->Reshape(x_info[0].name, {-1}),
            helper_->Reshape(y_info[0].name, {-1}),
            y_info[0].dtype)},
      0);
  auto reduce = helper_->MakeNode("ReduceMin", {all});
  AddAttribute(reduce, "keepdims", static_cast<int64_t>(0));
  auto equal = helper_->AutoCast(
      reduce->output(0), P2ODataType::INT32, P2ODataType::BOOL);

  // Paddle's shape inference leaves this output's type at float32, although
  // the kernel returns a bool. Whatever reads it here goes by the declared
  // type, so the value is given that type.
  helper_->AutoCast(
      equal, out_info[0].name, P2ODataType::BOOL, out_info[0].dtype);
}

}  // namespace paddle2onnx
