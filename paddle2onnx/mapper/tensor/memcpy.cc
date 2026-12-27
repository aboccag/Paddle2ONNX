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

#include "paddle2onnx/mapper/tensor/memcpy.h"

namespace paddle2onnx {
REGISTER_PIR_MAPPER(memcpy, MemcpyMapper)

// A copy to another device (Tensor.cpu(), Tensor.cuda()). An ONNX graph names
// no device: the runtime places each tensor itself.
void MemcpyMapper::Opset7() {
  helper_->MakeNode(
      "Identity", {GetInput("x")[0].name}, {GetOutput("out")[0].name});
}

}  // namespace paddle2onnx
