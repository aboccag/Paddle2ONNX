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

#pragma once
#include <string>
#include <vector>

#include "paddle2onnx/mapper/mapper.h"

namespace paddle2onnx {

class DiagMapper : public Mapper {
 public:
  DiagMapper(const PaddlePirParser& p,
             OnnxHelper* helper,
             int64_t op_id,
             bool if_in_cf_block)
      : Mapper(p, helper, op_id, if_in_cf_block) {
    GetAttr("offset", &offset_);
    GetAttr("padding_value", &padding_value_);
  }

  int32_t GetMinOpsetVersion(bool verbose) override;
  void Opset11() override;

 private:
  std::string Scalar(int64_t value);
  // [0, count) as int64, count a 0-D tensor.
  std::string Iota(const std::string& count);
  void VectorToMatrix(const std::string& x, const std::string& out);
  void MatrixToVector(const std::string& x, const std::string& out);

  int64_t offset_ = 0;
  float padding_value_ = 0;
};

}  // namespace paddle2onnx
