// Copyright 2024 The MediaPipe Authors.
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

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "mediapipe/calculators/tensor/inference_calculator.h"
#include "mediapipe/calculators/tensor/inference_runner.h"
#include "mediapipe/calculators/tensor/inference_runner_litert.h"
#include "mediapipe/calculators/tensor/litert/litert_service.h"
#include "mediapipe/calculators/tensor/tensor_span.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/memory_manager_service.h"
#include "mediapipe/framework/port/android_trace_section.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status_macros.h"
#include "mediapipe/gpu/gl_calculator_helper.h"
#include "mediapipe/util/tflite/tflite_model_loader.h"

#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <fstream>
#include <limits>

#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "mediapipe/util/cpu_util.h"
#endif

#if MEDIAPIPE_METAL_ENABLED
#include "mediapipe/gpu/MPPMetalHelper.h"
#endif  // MEDIAPIPE_METAL_ENABLED

namespace mediapipe {
namespace api2 {

namespace {
constexpr char kGpuPerformanceCores[] = "GPU_PERFORMANCE_CORES";

#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
std::string CpuList(const cpu_set_t& cpus) {
  std::string list;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &cpus)) {
      absl::StrAppend(&list, list.empty() ? "" : ",", cpu);
    }
  }
  return list;
}

// Some Android kernels keep an isolated core online. If their read-only status
// is exposed, avoid an affinity made entirely of unavailable cores. Otherwise
// the kernel's effective affinity mask is the available source of truth.
bool HasAvailableCore(const cpu_set_t& candidates) {
  std::ifstream status("/sys/devices/system/cpu/cpu0/core_ctl/global_state");
  int cpu = -1;
  int seen = 0;
  bool online = true;
  for (std::string field; status >> field;) {
    if (field == "CPU:") {
      status >> cpu;
      online = true;
    } else if (field == "Online:") {
      status >> online;
    } else if (field == "Isolated:") {
      bool isolated = false;
      if (status >> isolated && cpu >= 0 && cpu < CPU_SETSIZE &&
          CPU_ISSET(cpu, &candidates)) {
        ++seen;
        if (online && !isolated) {
          return true;
        }
      }
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return seen < CPU_COUNT(&candidates);
}

class GpuThreadAffinity {
 public:
  explicit GpuThreadAffinity(std::string requested_cores)
      : requested_cores_(std::move(requested_cores)) {}

  // Invoked on the GL executor. The occasional status read lets a long-running
  // graph restore system scheduling if the preferred cores become unavailable.
  void Refresh() {
    const auto now = std::chrono::steady_clock::now();
    if (now < next_check_) {
      return;
    }
    next_check_ = now + std::chrono::seconds(1);
    if (tid_ == 0) {
      Initialize();
    }
    if (CPU_COUNT(&preferred_) == 0) {
      return;
    }
    if (!HasAvailableCore(preferred_)) {
      Restore();
      return;
    }
    if (constrained_) {
      return;
    }
    if (sched_setaffinity(tid_, sizeof(preferred_), &preferred_) != 0) {
      ABSL_LOG_FIRST_N(WARNING, 1)
          << "LiteRT GPU CPU affinity unavailable tid=" << tid_
          << " requested=" << CpuList(preferred_);
      return;
    }
    constrained_ = true;
    cpu_set_t effective;
    if (sched_getaffinity(tid_, sizeof(effective), &effective) == 0) {
      ABSL_LOG(INFO) << "LiteRT GPU CPU affinity tid=" << tid_
                     << " original=" << CpuList(original_)
                     << " effective=" << CpuList(effective);
    }
  }

  void Restore() {
    if (!constrained_) {
      return;
    }
    if (sched_setaffinity(tid_, sizeof(original_), &original_) != 0) {
      ABSL_LOG_FIRST_N(WARNING, 1)
          << "Could not restore LiteRT GPU CPU affinity tid=" << tid_;
      return;
    }
    constrained_ = false;
    ABSL_LOG(INFO) << "LiteRT GPU CPU affinity restored tid=" << tid_;
  }

 private:
  void Initialize() {
    tid_ = gettid();
    if (sched_getaffinity(tid_, sizeof(original_), &original_) != 0) {
      ABSL_LOG(WARNING) << "Could not read LiteRT GPU CPU affinity tid=" << tid_;
      return;
    }
    if (requested_cores_.empty()) {
      for (const int cpu : InferPerformanceCoreIds()) {
        AddCore(cpu);
      }
    } else {
      for (const auto core : absl::StrSplit(requested_cores_, ',')) {
        int cpu = -1;
        if (!absl::SimpleAtoi(core, &cpu)) {
          ABSL_LOG(WARNING) << "Invalid LiteRT GPU CPU affinity core list: "
                            << requested_cores_;
          CPU_ZERO(&preferred_);
          return;
        }
        AddCore(cpu);
      }
    }
    if (CPU_COUNT(&preferred_) == 0 || CPU_EQUAL(&original_, &preferred_)) {
      ABSL_LOG(INFO) << "LiteRT GPU CPU affinity using system mask tid=" << tid_
                     << " effective=" << CpuList(original_);
      CPU_ZERO(&preferred_);
    }
  }

  void AddCore(int cpu) {
    if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &original_)) {
      CPU_SET(cpu, &preferred_);
    }
  }

  std::string requested_cores_;
  cpu_set_t original_{};
  cpu_set_t preferred_{};
  pid_t tid_ = 0;
  bool constrained_ = false;
  std::chrono::steady_clock::time_point next_check_{};
};
#endif
}  // namespace

// Inference calculator backend for LiteRt API.
// Note: The model has to be provided as a MP resource.
class InferenceCalculatorLiteRtImpl
    : public InferenceCalculatorNodeImpl<InferenceCalculatorLiteRt,
                                         InferenceCalculatorLiteRtImpl> {
 public:
  static absl::Status UpdateContract(CalculatorContract* cc);

  absl::Status Open(CalculatorContext* cc) override;
  absl::Status Close(CalculatorContext* cc) override;

 private:
  absl::StatusOr<std::vector<Tensor>> Process(
      CalculatorContext* cc, const TensorSpan& tensor_span) override;
  absl::StatusOr<std::unique_ptr<InferenceRunner>> CreateInferenceRunner(
      CalculatorContext* cc, bool use_program_cache);
  absl::StatusOr<TfLiteDelegatePtr> CreateDelegate(CalculatorContext* cc);

  mediapipe::GlCalculatorHelper gpu_helper_;
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  std::optional<GpuThreadAffinity> gpu_thread_affinity_;
#endif
  std::unique_ptr<InferenceRunner> inference_runner_;
  // Enable pooling of AHWBs in Tensor instances.
  MemoryManager* memory_manager_ = nullptr;
#if MEDIAPIPE_METAL_ENABLED
  MPPMetalHelper* metal_helper_ = nil;
#endif  // MEDIAPIPE_METAL_ENABLED
};

bool UseGpu(const mediapipe::InferenceCalculatorOptions& options) {
  return options.delegate().litert().has_gpu();
}

absl::Status InferenceCalculatorLiteRtImpl::UpdateContract(
    CalculatorContract* cc) {
  ABSL_RETURN_IF_ERROR(TensorContractCheck(cc));

  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  RET_CHECK(!options.model_path().empty() ^ kSideInModel(cc).IsConnected())
      << "Either model as side packet or model path in options is required.";

  cc->UseService(kMemoryManagerService).Optional();
  cc->UseService(kLiteRtService).Optional();
  if (cc->InputSidePackets().HasTag(kGpuPerformanceCores)) {
    cc->InputSidePackets().Tag(kGpuPerformanceCores).Set<std::string>();
  }
  if (UseGpu(options)) {
    ABSL_RETURN_IF_ERROR(mediapipe::GlCalculatorHelper::UpdateContract(cc));
  }
  return absl::OkStatus();
}

absl::Status InferenceCalculatorLiteRtImpl::Open(CalculatorContext* cc) {
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  if (cc->InputSidePackets().HasTag(kGpuPerformanceCores)) {
    gpu_thread_affinity_.emplace(
        cc->InputSidePackets().Tag(kGpuPerformanceCores).Get<std::string>());
  }
#endif
  if (cc->Service(kMemoryManagerService).IsAvailable()) {
    memory_manager_ = &cc->Service(kMemoryManagerService).GetObject();
  }

  if (UseGpu(cc->Options<mediapipe::InferenceCalculatorOptions>())) {
    ABSL_RETURN_IF_ERROR(gpu_helper_.Open(cc));
  }

  auto candidate = CreateInferenceRunner(cc, /*use_program_cache=*/true);
  const auto& gpu = cc->Options<InferenceCalculatorOptions>().delegate().litert().gpu();
  if (!candidate.ok() && gpu.cache_options().serialize_program_cache()) {
    ABSL_LOG(WARNING) << "LiteRT GPU initialization with cache failed: "
                      << candidate.status() << ". Retrying without the cache.";
    candidate = CreateInferenceRunner(cc, /*use_program_cache=*/false);
  }
  ABSL_ASSIGN_OR_RETURN(inference_runner_, std::move(candidate));
  return InferenceCalculatorNodeImpl::UpdateIoMapping(
      cc, inference_runner_->GetInputOutputTensorNames());
}

absl::StatusOr<std::vector<Tensor>> InferenceCalculatorLiteRtImpl::Process(
    CalculatorContext* cc, const TensorSpan& tensor_span) {
  std::vector<Tensor> output_tensors;
  if (UseGpu(cc->Options<mediapipe::InferenceCalculatorOptions>())) {
    ABSL_RETURN_IF_ERROR(gpu_helper_.RunInGlContext([&]() -> absl::Status {
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
      if (gpu_thread_affinity_) {
        gpu_thread_affinity_->Refresh();
      }
#endif
      const AndroidTraceSection inference_trace(
          AndroidTraceSection::Enabled()
              ? absl::StrCat("DG GPU inference ", cc->InputTimestamp().Value())
                    .c_str()
              : nullptr);
      ABSL_ASSIGN_OR_RETURN(output_tensors,
                            inference_runner_->Run(cc, tensor_span));
      return absl::OkStatus();
    }));
  } else {
    ABSL_ASSIGN_OR_RETURN(output_tensors,
                          inference_runner_->Run(cc, tensor_span));
  }

  return output_tensors;
}

absl::Status InferenceCalculatorLiteRtImpl::Close(CalculatorContext* cc) {
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  if (gpu_thread_affinity_) {
    gpu_thread_affinity_->Restore();
    gpu_thread_affinity_.reset();
  }
#endif
  inference_runner_ = nullptr;
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<InferenceRunner>>
InferenceCalculatorLiteRtImpl::CreateInferenceRunner(CalculatorContext* cc,
                                                       bool use_program_cache) {
  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  ABSL_ASSIGN_OR_RETURN(auto model_packet, GetModelAsPacket(cc));
  auto litert = options.delegate().litert();
  if (litert.has_gpu() && !use_program_cache) {
    litert.mutable_gpu()->clear_cache_options();
  }

  // If dispatch library path is not specified, try to get it from the service.
  if (litert.has_npu() && litert.npu().dispatch_library_path().empty() &&
      cc->Service(kLiteRtService).IsAvailable()) {
    auto& litert_service = cc->Service(kLiteRtService).GetObject();
    litert.mutable_npu()->set_dispatch_library_path(
        litert_service.GetDispatchLibraryPath());
  }
#if MEDIAPIPE_METAL_ENABLED
  void* metal_helper = nullptr;
  if (UseGpu(options)) {
    metal_helper_ = [[MPPMetalHelper alloc] initWithCalculatorContext:cc];
    metal_helper = (__bridge void*)metal_helper_;
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  return InferenceRunnerLiteRt::Create(
      std::move(model_packet), litert,
      options.has_input_output_config() ? &options.input_output_config()
                                        : nullptr,
      memory_manager_,
      UseGpu(options) ? gpu_helper_.GetSharedGlContext() : nullptr,
#if defined(__EMSCRIPTEN__)
      /*.webgpu_service=*/nullptr,
#endif  // __EMSCRIPTEN__
#if MEDIAPIPE_METAL_ENABLED
      metal_helper,
#endif  // MEDIAPIPE_METAL_ENABLED
      /*.litert_options=*/std::nullopt);
}

}  // namespace api2
}  // namespace mediapipe
