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
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "mediapipe/calculators/tensor/yolo_tensors_to_detections_calculator.pb.h"
#include "mediapipe/framework/api2/node.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/android_trace_section.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/util/detection_nms_util.h"

#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
#include "absl/log/absl_log.h"
#include "mediapipe/gpu/gl_base.h"
#include "mediapipe/gpu/gl_context.h"
#include "mediapipe/gpu/gl_context_options.pb.h"
#include "mediapipe/gpu/gpu_service.h"
#include "mediapipe/gpu/shader_util.h"
#endif

namespace mediapipe {
namespace api2 {

#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
namespace {

constexpr int kCompactLocalSize = 64;
// Each group reads contiguous spans of the original score planes. The result
// is the same five-channel layout as a compact model followed by its class IDs.
constexpr char kCompactYoloOutput[] = R"glsl(#version 310 es
layout(local_size_x = 64) in;
layout(location = 0) uniform highp uint anchors;
layout(location = 1) uniform highp uint classes;
layout(location = 2) uniform highp uint count;
layout(location = 3) uniform highp uint threshold_bits;
layout(std430, binding = 0) readonly buffer DenseOutput { highp uint dense[]; };
layout(std430, binding = 1) writeonly buffer CompactOutput { highp uint compact[]; };

// Order IEEE float bits, including signed zeros and subnormals, without
// changing precision. NaN never wins; a NaN first score stays first.
highp uint score_order(highp uint bits) {
  highp uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0u;
  return (bits >> 31u) == 0u ? 0x80000000u + magnitude : 0x80000000u - magnitude;
}

void main() {
  highp uint i = gl_GlobalInvocationID.x;
  if (i >= count) return;
  highp uint batch = i / anchors;
  highp uint anchor = i - batch * anchors;
  highp uint input_offset = batch * (4u + classes) * anchors + anchor;
  highp uint output_offset = batch * 5u * anchors + anchor;
  highp uint best_bits = dense[input_offset + 4u * anchors];
  highp uint best_order = score_order(best_bits);
  highp uint label = 0u;
  if (best_order != 0u) {
    for (highp uint c = 1u; c < classes; ++c) {
      highp uint bits = dense[input_offset + (4u + c) * anchors];
      highp uint order = score_order(bits);
      if (order > best_order) {
        best_order = order;
        best_bits = bits;
        label = c;
      }
    }
  }
  // The dense decoder accepts NaN scores. For rejected anchors the CPU reads
  // only the score plane, so leave the coordinates and label untouched.
  if (best_order == 0u || best_order >= score_order(threshold_bits)) {
    for (highp uint c = 0u; c < 4u; ++c) {
      compact[output_offset + c * anchors] = dense[input_offset + c * anchors];
    }
    compact[5u * count + i] = label;
  }
  compact[output_offset + 4u * anchors] = best_bits;
}
)glsl";

bool IsGpuOnlyBuffer(const Tensor& tensor) {
  return tensor.ready_as_opengl_buffer() && !tensor.ready_on_cpu() &&
         !tensor.ready_as_ahwb();
}

class GlReadMapping {
 public:
  GlReadMapping(GLuint name, GLsizeiptr bytes) {
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous_);
    glBindBuffer(GL_COPY_READ_BUFFER, name);
    data_ = glMapBufferRange(GL_COPY_READ_BUFFER, 0, bytes, GL_MAP_READ_BIT);
    if (!data_) error_ = glGetError();
  }

  GlReadMapping(const GlReadMapping&) = delete;
  GlReadMapping& operator=(const GlReadMapping&) = delete;
  ~GlReadMapping() { Unmap(); }

  const void* data() const { return data_; }
  GLenum error() const { return error_; }

  bool Unmap() {
    if (!active_) return false;
    const bool intact = data_ && glUnmapBuffer(GL_COPY_READ_BUFFER) == GL_TRUE;
    glBindBuffer(GL_COPY_READ_BUFFER, previous_);
    active_ = false;
    return intact;
  }

 private:
  GLint previous_ = 0;
  const void* data_ = nullptr;
  GLenum error_ = GL_NO_ERROR;
  bool active_ = true;
};

}  // namespace
#endif

// Decodes Ultralytics YOLOv8/v11 detect-head tensors into batched Detections.
class YoloTensorsToDetectionsCalculator : public Node {
  using BatchedDetections = std::vector<std::vector<Detection>>;

 public:
  static constexpr Input<std::vector<Tensor>> kInTensors{"TENSORS"};
  static constexpr Output<BatchedDetections> kOutDetections{"DETECTIONS"};
  MEDIAPIPE_NODE_CONTRACT(kInTensors, kOutDetections);

#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  ~YoloTensorsToDetectionsCalculator() override {
    if (compact_context_) {
      compact_context_->RunWithoutWaiting(
          [program = compact_program_, buffer = compact_buffer_] {
            glDeleteProgram(program);
            glDeleteBuffers(1, &buffer);
          });
    }
  }
#endif

  static absl::Status UpdateContract(CalculatorContract* cc) {
#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    if (!cc->Options<GlContextOptions>().gl_context_name().empty()) {
      cc->UseService(kGpuService).Optional();
    }
#endif
    return absl::OkStatus();
  }

  absl::Status Open(CalculatorContext* cc) override {
#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    shared_gl_readback_ =
        !cc->Options<GlContextOptions>().gl_context_name().empty() &&
        cc->Service(kGpuService).IsAvailable();
#endif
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

    const Tensor* classes = best_class ? &tensors[1] : nullptr;
    if (classes) {
      RET_CHECK(classes->element_type() == Tensor::ElementType::kInt32)
          << "class IDs must be int32";
      const auto& shape = classes->shape().dims;
      RET_CHECK(shape.size() == 2 && shape[0] == dims[0] && shape[1] == anchors)
          << "class IDs must have shape [batch, anchors]";
    }

    RET_CHECK_GE(dims[0], 0) << "expected a non-negative batch size";
    RET_CHECK_GE(anchors, 0) << "expected a non-negative anchor count";
    auto out = std::make_unique<BatchedDetections>(dims[0]);
    if (out->empty() || anchors == 0) {
      kOutDetections(cc).Send(std::move(out));
      return absl::OkStatus();
    }
    bool decoded = false;
#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
    if (shared_gl_readback_ && !shared_gl_readback_failed_ &&
        IsGpuOnlyBuffer(t) && (!classes || IsGpuOnlyBuffer(*classes)) &&
        GlContext::GetCurrent()) {
      decoded =
          DecodeSharedGl(t, classes, channels, anchors, channels_last, *out);
      shared_gl_readback_failed_ = !decoded;
    }
#endif
    if (!decoded) {
      std::optional<Tensor::CpuReadView> score_view;
      std::optional<Tensor::CpuReadView> class_view;
      {
        AndroidTraceSection trace("DG YOLO output view");
        auto scores = t.TryGetCpuReadView();
        if (!scores.ok()) return scores.status();
        score_view.emplace(std::move(*scores));
        if (classes) {
          auto ids = classes->TryGetCpuReadView();
          if (!ids.ok()) return ids.status();
          class_view.emplace(std::move(*ids));
        }
      }
      Decode(score_view->buffer<float>(),
             class_view ? class_view->buffer<int32_t>() : nullptr, channels,
             anchors, channels_last, *out);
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

#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  bool DecodeSharedGl(const Tensor& tensor, const Tensor* classes, int channels,
                      int anchors, bool channels_last, BatchedDetections& out) {
    if (!classes && !channels_last && options_.gpu_compact_output() &&
        !compact_failed_ && channels > 5 &&
        allowed_classes_.size() ==
            static_cast<size_t>(options_.num_classes())) {
      if (DecodeCompactGl(tensor, channels, anchors, out)) {
        return true;
      }
      compact_failed_ = true;
      ABSL_LOG(WARNING)
          << "YOLO GPU compaction failed, using shared GL mapping";
    }

    std::optional<Tensor::OpenGlBufferView> score_view;
    std::optional<Tensor::OpenGlBufferView> class_view;
    std::optional<GlReadMapping> scores;
    std::optional<GlReadMapping> labels;
    {
      AndroidTraceSection trace("DG YOLO output view");
      AndroidTraceSection shared("DG YOLO shared GL output view");
      // The view waits on the producer's fence in this GL context.
      score_view.emplace(tensor.GetOpenGlBufferReadView());
      scores.emplace(score_view->name(), tensor.bytes());
      if (classes && scores->data()) {
        class_view.emplace(classes->GetOpenGlBufferReadView());
        labels.emplace(class_view->name(), classes->bytes());
      }
    }
    if (!scores->data() || (labels && !labels->data())) {
      ABSL_LOG(WARNING) << "YOLO shared GL mapping failed, using CPU readback: "
                        << (scores->data() ? labels->error() : scores->error());
      return false;
    }
    Decode(static_cast<const float*>(scores->data()),
           labels ? static_cast<const int32_t*>(labels->data()) : nullptr,
           channels, anchors, channels_last, out);
    AndroidTraceSection unmap("DG YOLO unmap GL output");
    const bool labels_intact = !labels || labels->Unmap();
    const bool scores_intact = scores->Unmap();
    if (labels_intact && scores_intact) return true;
    for (auto& row : out) row.clear();
    ABSL_LOG(WARNING)
        << "YOLO shared GL output was invalidated, using CPU readback";
    return false;
  }

  bool DecodeCompactGl(const Tensor& tensor, int channels, int anchors,
                       BatchedDetections& out) {
    const int64_t count = static_cast<int64_t>(out.size()) * anchors;
    const int64_t bytes = count * 6 * static_cast<int>(sizeof(uint32_t));
    std::optional<Tensor::OpenGlBufferView> view;
    std::optional<GlReadMapping> mapping;
    {
      AndroidTraceSection trace("DG YOLO output view");
      AndroidTraceSection shared("DG YOLO shared GL output view");
      AndroidTraceSection compact("DG YOLO GPU compact");
      view.emplace(tensor.GetOpenGlBufferReadView());
      if (!DispatchCompact(view->name(), tensor.bytes(), channels - 4, anchors,
                           count, bytes)) {
        return false;
      }
      mapping.emplace(compact_buffer_, bytes);
    }
    if (!mapping->data()) {
      ABSL_LOG(WARNING) << "Could not map compact YOLO output: "
                        << mapping->error();
      return false;
    }
    const auto* scores = static_cast<const float*>(mapping->data());
    const auto* labels = reinterpret_cast<const int32_t*>(scores + 5 * count);
    // This output came from the dense layout, whose non-finite behavior is
    // preserved independently from the native compact-model contract.
    Decode(scores, labels, 5, anchors, /*channels_last=*/false, out,
           /*finite_scores_only=*/false);
    AndroidTraceSection unmap("DG YOLO unmap GL output");
    if (mapping->Unmap()) return true;
    for (auto& row : out) row.clear();
    return false;
  }

  bool InitializeCompact() {
    compact_context_ = GlContext::GetCurrent();
    if (compact_context_->gl_major_version() < 3 ||
        (compact_context_->gl_major_version() == 3 &&
         compact_context_->gl_minor_version() < 1)) {
      return false;
    }
    GLuint shader = 0;
    const bool compiled =
        GlhCompileShader(GL_COMPUTE_SHADER, kCompactYoloOutput, &shader);
    if (compiled) {
      compact_program_ = glCreateProgram();
      if (compact_program_) glAttachShader(compact_program_, shader);
    }
    glDeleteShader(shader);
    if (!compact_program_ || !GlhLinkProgram(compact_program_)) return false;
    glGenBuffers(1, &compact_buffer_);
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &max_compact_groups_);
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_compact_bytes_);
    return compact_buffer_ != 0;
  }

  bool DispatchCompact(GLuint input_buffer, int input_bytes, int classes,
                       int anchors, int64_t count, int64_t bytes) {
    if (!compact_program_ && !InitializeCompact()) return false;
    const int64_t groups = (count + kCompactLocalSize - 1) / kCompactLocalSize;
    if (groups > max_compact_groups_ || bytes > max_compact_bytes_ ||
        input_bytes <= 0 || input_bytes > max_compact_bytes_) {
      return false;
    }
    GLint previous_program = 0;
    GLint previous_buffer = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &previous_program);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING, &previous_buffer);
    struct IndexedBinding {
      GLint name = 0;
      GLint64 start = 0;
      GLint64 size = 0;
    };
    std::array<IndexedBinding, 2> previous;
    for (GLuint i = 0; i < previous.size(); ++i) {
      glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, i, &previous[i].name);
      if (previous[i].name) {
        glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_START, i,
                          &previous[i].start);
        glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, i, &previous[i].size);
      }
    }

    if (bytes != compact_buffer_bytes_) {
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, compact_buffer_);
      glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, GL_DYNAMIC_READ);
      compact_buffer_bytes_ = bytes;
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, input_buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, compact_buffer_);
    glUseProgram(compact_program_);
    glUniform1ui(0, anchors);
    glUniform1ui(1, classes);
    glUniform1ui(2, count);
    const float threshold = options_.conf_threshold();
    uint32_t threshold_bits;
    std::memcpy(&threshold_bits, &threshold, sizeof(threshold_bits));
    glUniform1ui(3, threshold_bits);
    glDispatchCompute(groups, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    const GLenum error = glGetError();

    glUseProgram(previous_program);
    for (GLuint i = 0; i < previous.size(); ++i) {
      const auto& binding = previous[i];
      if (binding.size > 0) {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, i, binding.name,
                          binding.start, binding.size);
      } else {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, binding.name);
      }
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, previous_buffer);
    if (error != GL_NO_ERROR) {
      ABSL_LOG(WARNING) << "Could not dispatch compact YOLO output: " << error;
      return false;
    }
    return true;
  }
#endif

  void Decode(const float* data, const int32_t* class_ids, int channels,
              int anchors, bool channels_last, BatchedDetections& out,
              bool finite_scores_only = true) const {
    std::vector<Candidate> candidates;
    for (size_t n = 0; n < out.size(); ++n) {
      const float* row = data + n * anchors * channels;
      candidates.clear();
      {
        AndroidTraceSection trace("DG YOLO score scan");
        if (class_ids) {
          const int32_t* labels = class_ids + n * anchors;
          CollectBestClasses(row, labels, anchors, channels_last,
                             finite_scores_only, candidates);
        } else {
          CollectClassScores(row, channels, anchors, channels_last, candidates);
        }
      }
      EmitDetections(row, channels, anchors, channels_last, candidates, out[n]);
    }
  }

  void CollectBestClasses(const float* row, const int32_t* labels, int anchors,
                          bool channels_last, bool finite_scores_only,
                          std::vector<Candidate>& candidates) const {
    const float* scores = row + 4 * (channels_last ? 1 : anchors);
    const int stride = channels_last ? 5 : 1;
    const float threshold = options_.conf_threshold();
    const int num_classes = options_.num_classes();
    for (int anchor = 0; anchor < anchors; ++anchor) {
      const float score = scores[anchor * stride];
      if (score < threshold || (finite_scores_only && !std::isfinite(score))) {
        continue;
      }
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
#if defined(__ANDROID__) && \
    MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
  bool shared_gl_readback_ = false;
  bool shared_gl_readback_failed_ = false;
  bool compact_failed_ = false;
  std::shared_ptr<GlContext> compact_context_;
  GLuint compact_program_ = 0;
  GLuint compact_buffer_ = 0;
  GLint max_compact_groups_ = 0;
  GLint64 max_compact_bytes_ = 0;
  GLsizeiptr compact_buffer_bytes_ = 0;
#endif
};

MEDIAPIPE_REGISTER_NODE(YoloTensorsToDetectionsCalculator);

}  // namespace api2
}  // namespace mediapipe
