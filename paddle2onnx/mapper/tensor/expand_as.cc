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

#include "paddle2onnx/mapper/tensor/expand_as.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace paddle2onnx {
REGISTER_MAPPER(expand_as_v2, ExpandAsMapper)
REGISTER_PIR_MAPPER(expand_as, ExpandAsMapper)

bool ExpandAsMapper::IsTargetShapeDynamic() const {
  return in_pir_mode &&
         std::any_of(target_shape_.begin(),
                     target_shape_.end(),
                     [](int64_t dim) { return dim < 0; });
}

int32_t ExpandAsMapper::GetMinOpsetVersion(bool verbose) {
  if (target_shape_.size() == 0 && !HasInput("target_tensor")) {
    Error() << "Attribute `target_shape` or input tensor `target_tensor` is "
               "not exist"
            << std::endl;
    return -1;
  }
  if (IsTargetShapeDynamic() && !HasInput("y")) {
    Error() << "The target shape has a dynamic dimension, and there is no "
               "target tensor to read it from."
            << std::endl;
    return -1;
  }
  Logger(verbose, 8) << RequireOpset(8) << std::endl;
  return 8;
}

void ExpandAsMapper::Opset8() {
  auto input_info = GetInput("X");
  auto output_info = GetOutput("Out");

  std::string target_shape = "";
  if (HasInput("target_tensor")) {
    auto info = GetInput("target_tensor");
    target_shape = helper_->MakeNode("Shape", {info[0].name})->output(0);
  } else if (IsTargetShapeDynamic()) {
    // target_shape is y's shape as it was known when the program was saved.
    target_shape =
        helper_->MakeNode("Shape", {GetInput("y")[0].name})->output(0);
  } else {
    target_shape =
        helper_->Constant(ONNX_NAMESPACE::TensorProto::INT64, target_shape_);
  }

  helper_->MakeNode(
      "Expand", {input_info[0].name, target_shape}, {output_info[0].name});
}

}  // namespace paddle2onnx
