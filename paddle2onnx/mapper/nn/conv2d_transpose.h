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

#pragma once
#include <string>
#include <vector>

#include "paddle2onnx/mapper/mapper.h"

namespace paddle2onnx {

class Conv2dTransposeMapper : public Mapper {
 public:
  Conv2dTransposeMapper(const PaddleParser& p,
                        OnnxHelper* helper,
                        int64_t block_id,
                        int64_t op_id)
      : Mapper(p, helper, block_id, op_id) {
    GetAttr("groups", &groups_);
    GetAttr("dilations", &dilations_);
    GetAttr("strides", &strides_);
    GetAttr("paddings", &paddings_);
    if (HasAttr("padding_algorithm")) {
      GetAttr("padding_algorithm", &padding_algorithm_);
    } else {
      padding_algorithm_ = "EXPLICIT";
    }
    GetAttr("data_format", &data_format_);

    if (HasAttr("output_padding")) {
      GetAttr("output_padding", &output_padding_);
    }
    if (HasAttr("output_size")) {
      GetAttr("output_size", &output_size_);
    }
    if (paddings_.size() == 2) {
      paddings_.push_back(paddings_[0]);
      paddings_.push_back(paddings_[1]);
    } else if (paddings_.size() == 4) {
      int32_t tmp = paddings_[1];
      paddings_[1] = paddings_[2];
      paddings_[2] = tmp;
    }
  }

  Conv2dTransposeMapper(const PaddlePirParser& p,
                        OnnxHelper* helper,
                        int64_t op_id,
                        bool c)
      : Mapper(p, helper, op_id, c) {
    in_pir_mode = true;
    GetAttr("groups", &groups_);
    GetAttr("dilations", &dilations_);
    GetAttr("strides", &strides_);
    GetAttr("paddings", &paddings_);
    GetAttr("padding_algorithm", &padding_algorithm_);
    GetAttr("data_format", &data_format_);

    if (HasAttr("output_padding")) {
      GetAttr("output_padding", &output_padding_);
    }
    if (HasAttr("output_size")) {
      GetAttr("output_size", &output_size_);
    }
    if (paddings_.size() == 2) {
      paddings_.push_back(paddings_[0]);
      paddings_.push_back(paddings_[1]);
    } else if (paddings_.size() == 4) {
      int32_t tmp = paddings_[1];
      paddings_[1] = paddings_[2];
      paddings_[2] = tmp;
    }
  }

  int32_t GetMinOpsetVersion(bool verbose) override;
  void Opset7() override;

 private:
  // Whether output_size picks one of several sizes the input could give.
  bool HasOutputSize();
  // The values of the output_size input, empty when it is not a constant.
  std::vector<int64_t> ConstantOutputSize();
  // Paddle's SAME padding for a known input size, as explicit padding. False,
  // and nothing changes, where ONNX's auto_pad says the same.
  bool ResolveSamePadding(bool has_output_size);
  // Whether auto_pad can differ from Paddle's SAME padding on a dynamic size.
  bool MayMissSamePadding();
  // The rows and columns output_size adds at the end, empty when they depend
  // on a dynamic size.
  std::vector<int64_t> ExtraOutput();

  std::vector<int64_t> dilations_;
  std::vector<int64_t> strides_;
  std::vector<int64_t> paddings_;
  std::vector<int64_t> output_padding_;
  std::vector<int64_t> output_size_;
  std::string padding_algorithm_;
  std::string data_format_;
  int64_t groups_;
};

}  // namespace paddle2onnx
