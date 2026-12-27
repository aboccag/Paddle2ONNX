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

#include "paddle2onnx/mapper/tensor/diag.h"

namespace paddle2onnx {
REGISTER_PIR_MAPPER(diag, DiagMapper)

int32_t DiagMapper::GetMinOpsetVersion(bool verbose) {
  auto rank = GetInput("x")[0].Rank();
  if (rank != 1 && rank != 2) {
    Error() << "Only a 1-D or 2-D input is supported, but its rank is " << rank
            << "." << std::endl;
    return -1;
  }
  // Range and ScatterElements.
  Logger(verbose, 11) << RequireOpset(11) << std::endl;
  return 11;
}

std::string DiagMapper::Scalar(int64_t value) {
  return helper_->Constant({}, ONNX_NAMESPACE::TensorProto::INT64, value);
}

std::string DiagMapper::Iota(const std::string& count) {
  return helper_->MakeNode("Range", {Scalar(0), count, Scalar(1)})->output(0);
}

void DiagMapper::Opset11() {
  auto x_info = GetInput("x");
  if (x_info[0].Rank() == 1) {
    VectorToMatrix(x_info[0].name);
  } else {
    MatrixToVector(x_info[0].name);
  }
}

// The values are scattered over a matrix of padding_value. Multiplying x by an
// identity matrix would be shorter and wrong: CCNet's x is -inf, and
// -inf * 0 is NaN.
void DiagMapper::VectorToMatrix(const std::string& x) {
  auto x_info = GetInput("x");
  auto n = helper_->Squeeze(helper_->MakeNode("Shape", {x})->output(0), {0});
  const int64_t abs_offset = offset_ < 0 ? -offset_ : offset_;
  auto side = n;
  if (abs_offset != 0) {
    side = helper_->MakeNode("Add", {n, Scalar(abs_offset)})->output(0);
  }

  // x[i] goes to row i, column i + offset (offset >= 0), or to row i - offset,
  // column i (offset < 0), in a matrix stored row by row.
  auto step = helper_->MakeNode("Add", {side, Scalar(1)})->output(0);
  auto index = helper_->MakeNode("Mul", {Iota(n), step})->output(0);
  if (offset_ > 0) {
    index = helper_->MakeNode("Add", {index, Scalar(offset_)})->output(0);
  } else if (offset_ < 0) {
    auto start =
        helper_->MakeNode("Mul", {side, Scalar(abs_offset)})->output(0);
    index = helper_->MakeNode("Add", {index, start})->output(0);
  }

  auto side_1d = helper_->Unsqueeze(side, {0});
  auto numel = helper_->MakeNode("Mul", {side_1d, side_1d})->output(0);
  auto padding = helper_->Constant(
      {1}, ONNX_NAMESPACE::TensorProto::FLOAT, padding_value_);
  padding =
      helper_->AutoCast(padding, P2ODataType::FP32, x_info[0].dtype);
  auto matrix = helper_->MakeNode("Expand", {padding, numel})->output(0);
  auto scatter = helper_->MakeNode("ScatterElements", {matrix, index, x});
  AddAttribute(scatter, "axis", static_cast<int64_t>(0));
  auto shape = helper_->Concat({side_1d, side_1d}, 0);
  helper_->MakeNode(
      "Reshape", {scatter->output(0), shape}, {GetOutput("out")[0].name});
}

void DiagMapper::MatrixToVector(const std::string& x) {
  auto shape = helper_->MakeNode("Shape", {x})->output(0);
  auto rows = helper_->Squeeze(helper_->Slice(shape, {0}, {0}, {1}), {0});
  auto cols = helper_->Squeeze(helper_->Slice(shape, {0}, {1}, {2}), {0});

  // The diagonal starts at (0, offset) or (-offset, 0) and stops at the first
  // edge it meets. Range is empty for a negative count, which is what Paddle
  // returns for an offset outside the matrix.
  auto left_rows = rows;
  auto left_cols = cols;
  auto start = Scalar(offset_ > 0 ? offset_ : 0);
  if (offset_ > 0) {
    left_cols = helper_->MakeNode("Sub", {cols, Scalar(offset_)})->output(0);
  } else if (offset_ < 0) {
    left_rows = helper_->MakeNode("Add", {rows, Scalar(offset_)})->output(0);
    start = helper_->MakeNode("Mul", {cols, Scalar(-offset_)})->output(0);
  }
  // Min takes int64 from opset 12 only.
  auto rows_first =
      helper_->MakeNode("Less", {left_rows, left_cols})->output(0);
  auto count = helper_->MakeNode("Where", {rows_first, left_rows, left_cols})
                   ->output(0);

  auto step = helper_->MakeNode("Add", {cols, Scalar(1)})->output(0);
  auto index = helper_->MakeNode("Mul", {Iota(count), step})->output(0);
  index = helper_->MakeNode("Add", {index, start})->output(0);
  auto flat = helper_->Reshape(x, {-1});
  auto gather =
      helper_->MakeNode("Gather", {flat, index}, {GetOutput("out")[0].name});
  AddAttribute(gather, "axis", static_cast<int64_t>(0));
}

}  // namespace paddle2onnx
