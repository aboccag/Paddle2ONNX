// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

#include <set>
#include <string>

#include "paddle2onnx/mapper/mapper.h"

namespace paddle2onnx {

// Paddle holds the operand of scale and full_like in a tensor of shape [1],
// and the ONNX result of a 0-D input is then 1-D. Correcting it changes the
// graph, so a result that only reaches the uses below, none of which can tell
// the two apart, is left as it always was. Any other use counts.
inline bool IsScalarRankSeen(const PaddlePirParser& parser,
                             const pir::Value& value,
                             std::set<const pir::Operation*>* visited) {
  static const std::set<std::string> kBroadcasting = {
      "pd_op.add", "pd_op.subtract", "pd_op.multiply", "pd_op.divide"};
  static const std::set<std::string> kSameRank = {
      "pd_op.cast", "pd_op.scale", "pd_op.scale_"};
  // They reshape every element of the list themselves.
  static const std::set<std::string> kListReaders = {"pd_op.stack",
                                                     "pd_op.bilinear_interp"};
  auto* producer = value.defining_op();
  for (auto it = value.use_begin(); it != value.use_end(); ++it) {
    auto* user = it->owner();
    if (!visited->insert(user).second) continue;
    if (producer == nullptr || user->GetParent() != producer->GetParent()) {
      return true;
    }
    const auto name = user->name();
    if (name == "pd_op.arange") continue;  // a single element will do as a bound
    if (name == "builtin.combine") {
      auto list = user->result(0);
      for (auto use = list.use_begin(); use != list.use_end(); ++use) {
        if (kListReaders.count(use->owner()->name()) == 0) return true;
      }
      continue;
    }
    const bool broadcasting = kBroadcasting.count(name) > 0;
    if (!broadcasting && kSameRank.count(name) == 0) return true;
    auto result = user->result(0);
    if (broadcasting &&
        parser.GetTensorInfo(std::string(), result.type()).Rank() > 0) {
      continue;  // the other operand sets the rank
    }
    if (IsScalarRankSeen(parser, result, visited)) return true;
  }
  return false;
}

inline bool IsScalarRankSeen(const PaddlePirParser& parser, int64_t op_id,
                             bool in_sub_block) {
  auto* op = in_sub_block ? parser.sub_blocks_ops[op_id]
                          : parser.global_blocks_ops[op_id];
  std::set<const pir::Operation*> visited;
  return IsScalarRankSeen(parser, op->result(0), &visited);
}

}  // namespace paddle2onnx
