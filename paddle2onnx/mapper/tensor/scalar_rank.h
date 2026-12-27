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
#include <vector>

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

// squeeze() without axes keeps every dynamic dimension in the shape Paddle
// declares, whatever is 1 at run time: the declared rank can be too high.
inline bool DeclaresWrongRank(const PaddlePirParser& parser,
                              const pir::Operation& op) {
  const auto name = op.name();
  if (name != "pd_op.squeeze" && name != "pd_op.squeeze_") return false;
  auto* axes = op.operand_source(1).defining_op();
  if (axes != nullptr && axes->name() == "pd_op.full_int_array" &&
      !IsEmptyIntArray(op.operand_source(1))) {
    return false;
  }
  for (auto dim :
       parser.GetTensorInfo(std::string(), op.operand_source(0).type()).shape) {
    if (dim < 0) return true;
  }
  return false;
}

inline bool AnyDeclaresWrongRank(const PaddlePirParser& parser,
                                 const pir::Block& block) {
  for (auto& op : block) {
    if (DeclaresWrongRank(parser, op)) return true;
    for (size_t i = 0; i < op.num_regions(); ++i) {
      for (auto& inner : op.region(i)) {
        if (AnyDeclaresWrongRank(parser, inner)) return true;
      }
    }
  }
  return false;
}

// Whether the declared rank of an operand of `user` can be wrong: something it
// is computed from, through any operators, is such a squeeze(). What enters a
// block or leaves a branch or a loop is not followed: there, one anywhere in
// the program counts.
inline bool IsRankUncertain(const PaddlePirParser& parser,
                            pir::Operation* user,
                            const pir::Value& operand) {
  std::set<const pir::Operation*> visited;
  std::vector<pir::Value> pending = {operand};
  while (!pending.empty()) {
    auto value = pending.back();
    pending.pop_back();
    if (!value) continue;  // an optional input that is not given
    auto* op = value.defining_op();
    if (op == nullptr || op->num_regions() > 0) {
      if (AnyDeclaresWrongRank(parser, *user->GetParentProgram()->block())) {
        return true;
      }
      continue;
    }
    if (!visited.insert(op).second) continue;
    if (DeclaresWrongRank(parser, *op)) return true;
    if (op->name() == "pd_op.reshape" || op->name() == "pd_op.reshape_") {
      // The length of the shape it is given is the rank of the result, and is
      // as certain as what that shape is computed from.
      auto length = parser.GetTensorInfo(std::string(),
                                         op->operand_source(1).type()).shape;
      if (length.size() == 1 && length[0] >= 0) {
        pending.push_back(op->operand_source(1));
        continue;
      }
    }
    for (auto& source : op->operands_source()) pending.push_back(source);
  }
  return false;
}

// Whether an operand of `user` can be 0-D at run time. Where the declared rank
// can be wrong, so can the place of the known dimensions: none excludes it.
inline bool MayBeScalar(const PaddlePirParser& parser,
                        pir::Operation* user, const pir::Value& value) {
  return parser.GetTensorInfo(std::string(), value.type()).shape.empty() ||
         IsRankUncertain(parser, user, value);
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
      // Only a value declared 0-D is reshaped for its place in the list.
      if (!parser.GetTensorInfo(std::string(), value.type()).shape.empty()) {
        return true;
      }
      auto list = user->result(0);
      for (auto use = list.use_begin(); use != list.use_end(); ++use) {
        if (kListReaders.count(use->owner()->name()) == 0) return true;
      }
      continue;
    }
    const bool broadcasting = IsBroadcasting(name);
    if (!broadcasting && !IsRankKeeping(name)) return true;
    auto result = user->result(0);
    if (broadcasting && !MayBeScalar(parser, user, result)) {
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
  return MayBeScalar(parser, op, op->operand_source(0)) &&
         IsScalarRankSeen(parser, op->result(0), &visited);
}

}  // namespace paddle2onnx
