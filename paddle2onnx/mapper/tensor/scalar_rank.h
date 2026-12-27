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

// These give their operands' rank, the first ones broadcast.
inline bool IsBroadcasting(const std::string& name) {
  return name == "pd_op.add" || name == "pd_op.subtract" ||
         name == "pd_op.multiply" || name == "pd_op.divide";
}

inline bool IsRankKeeping(const std::string& name) {
  return name == "pd_op.cast" || name == "pd_op.scale" ||
         name == "pd_op.scale_";
}

inline pir::Value OperandSource(const PaddlePirParser& parser, int64_t op_id,
                                bool in_sub_block, int64_t index) {
  auto* op = in_sub_block ? parser.sub_blocks_ops[op_id]
                          : parser.global_blocks_ops[op_id];
  return op->operand_source(index);
}

// The list of axes squeeze() passes when it is given none.
inline bool IsEmptyIntArray(const pir::Value& value) {
  auto* op = value.defining_op();
  return op != nullptr && op->name() == "pd_op.full_int_array" &&
         op->attribute<pir::ArrayAttribute>("value").size() == 0;
}

// Whether a value can be 0-D at run time. The declared rank does not settle it:
// squeeze() without axes keeps every dynamic dimension in the declared shape.
inline bool MayBeScalar(const PaddlePirParser& parser,
                        const pir::Value& value) {
  auto shape = parser.GetTensorInfo(std::string(), value.type()).shape;
  if (shape.empty()) return true;
  for (auto dim : shape) {
    if (dim >= 0) return false;  // squeeze() has already left out the ones
  }
  auto* op = value.defining_op();
  if (op == nullptr) return false;
  const auto name = op->name();
  if (name == "pd_op.squeeze" || name == "pd_op.squeeze_") {
    return IsEmptyIntArray(op->operand_source(1));
  }
  if (IsRankKeeping(name)) return MayBeScalar(parser, op->operand_source(0));
  return IsBroadcasting(name) && MayBeScalar(parser, op->operand_source(0)) &&
         MayBeScalar(parser, op->operand_source(1));
}

// Paddle holds the operand of scale and full_like in a tensor of shape [1],
// and the ONNX result of a 0-D input is then 1-D. Correcting it changes the
// graph, so a result that only reaches the uses below, none of which can tell
// the two apart, is left as it always was. Any other use counts.
inline bool IsScalarRankSeen(const PaddlePirParser& parser,
                             const pir::Value& value,
                             std::set<const pir::Operation*>* visited) {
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
    const bool broadcasting = IsBroadcasting(name);
    if (!broadcasting && !IsRankKeeping(name)) return true;
    auto result = user->result(0);
    if (broadcasting && !MayBeScalar(parser, result)) {
      continue;  // the other operand sets the rank
    }
    if (IsScalarRankSeen(parser, result, visited)) return true;
  }
  return false;
}

// Whether the operator must make its result 0-D for a 0-D first operand.
inline bool NeedsScalarResult(const PaddlePirParser& parser, int64_t op_id,
                              bool in_sub_block) {
  auto* op = in_sub_block ? parser.sub_blocks_ops[op_id]
                          : parser.global_blocks_ops[op_id];
  std::set<const pir::Operation*> visited;
  return MayBeScalar(parser, op->operand_source(0)) &&
         IsScalarRankSeen(parser, op->result(0), &visited);
}

}  // namespace paddle2onnx
