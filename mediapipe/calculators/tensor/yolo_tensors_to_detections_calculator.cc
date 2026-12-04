// Copyright 2026 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "mediapipe/util/detection_nms_util.h"
#include "mediapipe/calculators/tensor/yolo_tensors_to_detections_calculator.pb.h"
#include "mediapipe/framework/api2/node.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/android_trace_section.h"
#include "mediapipe/framework/port/ret_check.h"

namespace mediapipe {
namespace api2 {

// Decodes Ultralytics YOLOv8/v11 detect-head tensors into batched Detections.
class YoloTensorsToDetectionsCalculator : public Node {
 public:
  static constexpr Input<std::vector<Tensor>> kInTensors{"TENSORS"};
  static constexpr Output<std::vector<std::vector<Detection>>> kOutDetections{
      "DETECTIONS"};
  MEDIAPIPE_NODE_CONTRACT(kInTensors, kOutDetections);

  absl::Status Open(CalculatorContext* cc) override {
    options_ = cc->Options<mediapipe::YoloTensorsToDetectionsCalculatorOptions>();
    RET_CHECK_GT(options_.num_classes(), 0)
        << "num_classes must be set and > 0";
    RET_CHECK_GE(options_.input_width(), 0) << "input_width must be >= 0";
    RET_CHECK_GE(options_.input_height(), 0) << "input_height must be >= 0";
    RET_CHECK_EQ(options_.input_width() > 0, options_.input_height() > 0)
        << "input_width and input_height must both be set (>0) or both unset; "
           "got width=" << options_.input_width()
        << " height=" << options_.input_height();
    if (options_.input_width() > 0 && options_.input_height() > 0) {
      inv_w_ = 1.0f / static_cast<float>(options_.input_width());
      inv_h_ = 1.0f / static_cast<float>(options_.input_height());
    }
    RET_CHECK(options_.allow_classes().empty() ||
              options_.ignore_classes().empty())
        << "allow_classes and ignore_classes are mutually exclusive";
    if (options_.accept_best_class()) {
      RET_CHECK(options_.allow_classes().empty() &&
                options_.ignore_classes().empty())
          << "class filters require the original score planes";
    }
    std::vector<bool> class_allowed(options_.num_classes(),
                                    options_.allow_classes().empty());
    for (int c : options_.allow_classes()) {
      if (c >= 0 && c < options_.num_classes()) class_allowed[c] = true;
    }
    for (int c : options_.ignore_classes()) {
      if (c >= 0 && c < options_.num_classes()) class_allowed[c] = false;
    }
    for (int c = 0; c < options_.num_classes(); ++c) {
      if (class_allowed[c]) allowed_classes_.push_back(c);
    }
    return absl::OkStatus();
  }

  absl::Status Process(CalculatorContext* cc) override {
    AndroidTraceSection trace("DG YOLO decode");
    const auto& tensors = *kInTensors(cc);
    const bool best_class = options_.accept_best_class() && tensors.size() == 2;
    RET_CHECK(tensors.size() == 1 || best_class)
        << "expected a score tensor or compact boxes/scores and class IDs";
    const Tensor& t = tensors[0];
    RET_CHECK(t.element_type() == Tensor::ElementType::kFloat32)
        << "only float32 output is supported";
    const auto& dims = t.shape().dims;
    RET_CHECK_EQ(dims.size(), 3) << "expected a rank-3 tensor";

    const bool channels_last =
        options_.layout() ==
        mediapipe::YoloTensorsToDetectionsCalculatorOptions::CHANNELS_LAST;
    const int channels = dims[channels_last ? 2 : 1];
    const int anchors = dims[channels_last ? 1 : 2];
    RET_CHECK_EQ(channels, best_class ? 5 : 4 + options_.num_classes())
        << "unexpected YOLO output channel count: " << channels;

    if (best_class) {
      const Tensor& classes = tensors[1];
      RET_CHECK(classes.element_type() == Tensor::ElementType::kInt32)
          << "class IDs must be int32";
      const auto& shape = classes.shape().dims;
      RET_CHECK(shape.size() == 2 && shape[0] == dims[0] && shape[1] == anchors)
          << "class IDs must have shape [batch, anchors]";
    }

    std::optional<Tensor::CpuReadView> class_view;
    auto view = [&] {
      AndroidTraceSection trace("DG YOLO output view");
      if (best_class) class_view.emplace(tensors[1].GetCpuReadView());
      return t.GetCpuReadView();
    }();
    const float* data = view.buffer<float>();
    const int32_t* class_ids = class_view ? class_view->buffer<int32_t>() : nullptr;

    auto out = std::make_unique<std::vector<std::vector<Detection>>>(dims[0]);
    std::vector<Candidate> candidates;
    for (int n = 0; n < dims[0]; ++n) {
      const float* row = data + static_cast<size_t>(n) * anchors * channels;
      candidates.clear();
      {
        AndroidTraceSection trace("DG YOLO score scan");
        if (class_ids) {
          const int32_t* labels = class_ids + static_cast<size_t>(n) * anchors;
          CollectBestClasses(row, labels, anchors, channels_last, candidates);
        } else {
          CollectClassScores(row, channels, anchors, channels_last, candidates);
        }
      }
      EmitDetections(row, channels, anchors, channels_last, candidates,
                     (*out)[n]);
    }

    kOutDetections(cc).Send(std::move(out));
    return absl::OkStatus();
  }

 private:
  struct Candidate {
    int anchor;
    int label;
    float score;
  };

  void CollectBestClasses(const float* row, const int32_t* labels, int anchors,
                          bool channels_last,
                          std::vector<Candidate>& candidates) const {
    const float* scores = row + 4 * (channels_last ? 1 : anchors);
    const int stride = channels_last ? 5 : 1;
    const float threshold = options_.conf_threshold();
    const int num_classes = options_.num_classes();
    for (int anchor = 0; anchor < anchors; ++anchor) {
      const float score = scores[anchor * stride];
      if (score < threshold || !std::isfinite(score)) continue;
      const int32_t label = labels[anchor];
      if (label < 0 || label >= num_classes) continue;
      candidates.push_back({anchor, label, score});
    }
  }

  void CollectClassScores(const float* row, int channels, int anchors,
                          bool channels_last,
                          std::vector<Candidate>& candidates) const {
    if (allowed_classes_.empty()) return;
    constexpr int kAnchorBlock = 256;
    std::array<float, kAnchorBlock> scores;
    std::array<int, kAnchorBlock> labels;
    const int first_class = allowed_classes_.front();
    const float threshold = options_.conf_threshold();
    for (int begin = 0; begin < anchors; begin += kAnchorBlock) {
      const int count = std::min(kAnchorBlock, anchors - begin);
      std::fill_n(labels.begin(), count, first_class);
      if (channels_last) {
        for (int i = 0; i < count; ++i) {
          const float* classes = row + (begin + i) * channels + 4;
          scores[i] = classes[first_class];
          for (size_t j = 1; j < allowed_classes_.size(); ++j) {
            const int c = allowed_classes_[j];
            if (classes[c] > scores[i]) {
              scores[i] = classes[c];
              labels[i] = c;
            }
          }
        }
      } else {
        // Walk contiguous pieces of the score planes. Processing classes in
        // order with a strict comparison preserves the original tie behavior.
        std::copy_n(row + (4 + first_class) * anchors + begin, count,
                    scores.begin());
        for (size_t j = 1; j < allowed_classes_.size(); ++j) {
          const int c = allowed_classes_[j];
          const float* plane = row + (4 + c) * anchors + begin;
          for (int i = 0; i < count; ++i) {
            const float score = plane[i];
            const bool better = score > scores[i];
            scores[i] = better ? score : scores[i];
            labels[i] = better ? c : labels[i];
          }
        }
      }
      for (int i = 0; i < count; ++i) {
        if (scores[i] < threshold) continue;
        candidates.push_back({begin + i, labels[i], scores[i]});
      }
    }
  }

  void EmitDetections(const float* row, int channels, int anchors,
                      bool channels_last, std::vector<Candidate>& candidates,
                      std::vector<Detection>& detections) const {
    AndroidTraceSection trace("DG YOLO materialize");
    const int k = options_.max_detections_before_nms();
    if (k >= 0 && candidates.size() > static_cast<size_t>(k)) {
      std::partial_sort(
          candidates.begin(), candidates.begin() + k, candidates.end(),
          [](const Candidate& l, const Candidate& r) { return l.score > r.score; });
      candidates.resize(k);
    }
    detections.reserve(candidates.size());
    const int stride = channels_last ? 1 : anchors;
    for (const Candidate& candidate : candidates) {
      const float* box = row + (channels_last ? candidate.anchor * channels
                                               : candidate.anchor);
      float cx = box[0], cy = box[stride], w = box[2 * stride], h = box[3 * stride];
      if (inv_w_ > 0.0f) {  // model emits pixel-space boxes -> normalize to [0,1]
        cx *= inv_w_;
        w *= inv_w_;
        cy *= inv_h_;
        h *= inv_h_;
      }
      Detection& d = detections.emplace_back();
      auto* loc = d.mutable_location_data();
      loc->set_format(LocationData::RELATIVE_BOUNDING_BOX);
      auto* bb = loc->mutable_relative_bounding_box();
      bb->set_xmin(cx - w / 2.0f);
      bb->set_ymin(cy - h / 2.0f);
      bb->set_width(w);
      bb->set_height(h);
      d.add_score(candidate.score);
      d.add_label_id(candidate.label);
    }

    TileLocalNms(&detections);
    const int post = options_.max_detections_after_tile_nms();
    if (post > 0 && detections.size() > static_cast<size_t>(post)) {
      // TileLocalNms sorts the retained boxes when enabled.
      if (options_.tile_local_nms_iou_threshold() <= 0.0f) {
        std::partial_sort(
            detections.begin(), detections.begin() + post, detections.end(),
            [](const Detection& l, const Detection& r) {
              return l.score(0) > r.score(0);
            });
      }
      detections.resize(post);
    }
  }

  // Greedy axis-aligned NMS within one row (tile), via the shared util. Per-row
  // only; never compares across rows.
  // Disabled when threshold <= 0. Result is in descending-score order.
  void TileLocalNms(std::vector<Detection>* dets) const {
    const float thr = options_.tile_local_nms_iou_threshold();
    if (thr <= 0.0f || dets->size() < 2) return;
    *dets = GreedyDetectionNms(std::move(*dets), thr,
                               options_.tile_local_nms_class_agnostic());
  }

  mediapipe::YoloTensorsToDetectionsCalculatorOptions options_;
  float inv_w_ = 0.0f;  // 1/input_width when normalizing pixel-space boxes
  float inv_h_ = 0.0f;  // 1/input_height; 0 => boxes already normalized
  // Class IDs that survive allow_classes/ignore_classes filtering, in order.
  std::vector<int> allowed_classes_;
};

MEDIAPIPE_REGISTER_NODE(YoloTensorsToDetectionsCalculator);

}  // namespace api2
}  // namespace mediapipe
