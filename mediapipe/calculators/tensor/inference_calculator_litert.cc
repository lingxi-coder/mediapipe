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

#include <deque>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"          // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/str_cat.h"       // from @com_google_absl
#include "absl/time/time.h"             // from @com_google_absl
#include "litert/cc/litert_macros.h"    // from @litert
#include "litert/cc/litert_options.h"   // from @litert
#include "litert/tflite_support/op_resolver/op_resolver.h"  // from @litert
#include "mediapipe/calculators/tensor/inference_calculator.h"
#include "mediapipe/calculators/tensor/inference_runner.h"
#include "mediapipe/calculators/tensor/inference_runner_litert.h"
#include "mediapipe/calculators/tensor/litert/litert_service.h"
#include "mediapipe/calculators/tensor/tensor_span.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/memory_manager_service.h"
#include "mediapipe/framework/port.h"
#include "mediapipe/framework/port/android_trace_section.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/util/tflite/tflite_model_loader.h"
#include "tflite/mutable_op_resolver.h"  // from @litert

#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <fstream>
#include <limits>
#include <string>

#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "mediapipe/util/cpu_util.h"
#endif

#if !MEDIAPIPE_DISABLE_GPU
#include "mediapipe/gpu/gl_calculator_helper.h"
#endif  // !MEDIAPIPE_DISABLE_GPU

#if MEDIAPIPE_METAL_ENABLED
#include "mediapipe/gpu/MPPMetalHelper.h"
#endif  // MEDIAPIPE_METAL_ENABLED

namespace mediapipe {
namespace api2 {

using LiteRtOptions = InferenceCalculatorOptions::Delegate::LiteRt;

namespace {
constexpr char kGpuPerformanceCores[] = "GPU_PERFORMANCE_CORES";
constexpr char kDroppedInput[] = "DROPPED";
constexpr char kNpuModel[] = "NPU_MODEL";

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
  absl::Status HandleInferenceError(CalculatorContext* cc,
                                    const absl::Status& status) override;
  absl::StatusOr<std::vector<Tensor>> RunInference(
      CalculatorContext* cc, const TensorSpan& tensor_span);
  absl::Status OpenNextBackend(CalculatorContext* cc);
  absl::Status OpenRunner(CalculatorContext* cc, LiteRtOptions options);
  absl::StatusOr<std::unique_ptr<InferenceRunner>> CreateInferenceRunner(
      CalculatorContext* cc, LiteRtOptions options);

#if !MEDIAPIPE_DISABLE_GPU
  mediapipe::GlCalculatorHelper gpu_helper_;
#endif  // !MEDIAPIPE_DISABLE_GPU
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  std::optional<GpuThreadAffinity> gpu_thread_affinity_;
#endif
  std::unique_ptr<InferenceRunner> inference_runner_;
  std::deque<LiteRtOptions> pending_backends_;
  const char* selected_backend_ = nullptr;
  bool reported_backend_ = false;
  bool use_gpu_ = false;
  // Enable pooling of AHWBs in Tensor instances.
  MemoryManager* memory_manager_ = nullptr;
};

namespace {

// Returns the OP_RESOLVER (or deprecated CUSTOM_OP_RESOLVER) side packet, or
// nullptr if not connected. LiteRT needs a tflite::MutableOpResolver.
absl::StatusOr<const tflite::MutableOpResolver*> GetOpResolver(
    CalculatorContext* cc) {
  if (InferenceCalculator::kSideInOpResolver(cc).IsConnected()) {
    const auto* resolver = dynamic_cast<const tflite::MutableOpResolver*>(
        &InferenceCalculator::kSideInOpResolver(cc).Get());
    RET_CHECK(resolver != nullptr)
        << "OP_RESOLVER must be a tflite::MutableOpResolver.";
    return resolver;
  }
  if (InferenceCalculator::kSideInCustomOpResolver(cc).IsConnected()) {
    return &InferenceCalculator::kSideInCustomOpResolver(cc).Get();
  }
  return nullptr;
}

}  // namespace

absl::Status InferenceCalculatorLiteRtImpl::UpdateContract(
    CalculatorContract* cc) {
  ABSL_RETURN_IF_ERROR(TensorContractCheck(cc));

  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  const auto& litert = options.delegate().litert();
  RET_CHECK(!options.model_path().empty() ^ kSideInModel(cc).IsConnected())
      << "Either model as side packet or model path in options is required.";
  if (cc->InputSidePackets().HasTag(kNpuModel)) {
    RET_CHECK(litert.sequential_fallback() &&
              litert.npu().has_precompiled_model_path())
        << "NPU_MODEL requires sequential fallback with a precompiled model.";
    cc->InputSidePackets().Tag(kNpuModel).Set<TfLiteModelPtr>();
  }

  cc->UseService(kMemoryManagerService).Optional();
  cc->UseService(kLiteRtService).Optional();
  if (cc->InputSidePackets().HasTag(kGpuPerformanceCores)) {
    cc->InputSidePackets().Tag(kGpuPerformanceCores).Set<std::string>();
  }
  if (cc->InputSidePackets().HasTag(kLiteRtTestFenceTimeoutAfter)) {
    cc->InputSidePackets().Tag(kLiteRtTestFenceTimeoutAfter).Set<int>();
  }
  if (cc->Outputs().HasTag(kDroppedInput)) {
    cc->Outputs().Tag(kDroppedInput).Set<bool>();
  }
  if (litert.has_gpu()) {
#if MEDIAPIPE_DISABLE_GPU
    if (!litert.sequential_fallback()) {
      return absl::UnimplementedError(
          "InferenceCalculatorLiteRt was built without GPU support. Request "
          "the CPU accelerator instead.");
    }
#else
    ABSL_RETURN_IF_ERROR(mediapipe::GlCalculatorHelper::UpdateContract(
        cc, /*request_gpu_as_optional=*/litert.sequential_fallback()));
#endif  // MEDIAPIPE_DISABLE_GPU
  }
  return absl::OkStatus();
}

absl::Status InferenceCalculatorLiteRtImpl::Open(CalculatorContext* cc) {
  const auto& options =
      cc->Options<InferenceCalculatorOptions>().delegate().litert();
  if (cc->Outputs().HasTag(kDroppedInput)) {
    RET_CHECK(GetInputOutputConfig(cc).feedback_tensor_links().empty())
        << "Dropping unready inputs requires stateless inference.";
  }
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  if (cc->InputSidePackets().HasTag(kGpuPerformanceCores)) {
    gpu_thread_affinity_.emplace(
        cc->InputSidePackets().Tag(kGpuPerformanceCores).Get<std::string>());
  }
#endif
  if (cc->Service(kMemoryManagerService).IsAvailable()) {
    memory_manager_ = &cc->Service(kMemoryManagerService).GetObject();
  }

  // Builds without the hook that completes a deferred creation on the first
  // packet (open source) cannot honor defer_runner_creation and create the
  // runner here. Internal builds return above when the option is set.
  if (options.defer_runner_creation()) {
    ABSL_LOG(WARNING) << "defer_runner_creation is not supported in this "
                         "build. Creating the inference runner for "
                      << cc->NodeName() << " in Open().";
  }
  if (!options.sequential_fallback()) {
    return OpenRunner(cc, options);
  }

  const auto io_config = GetInputOutputConfig(cc);
  RET_CHECK(io_config.feedback_tensor_links().empty())
      << "Sequential accelerator fallback requires stateless inference.";
  // A retry receives the same input span after the current runner's remap.
  RET_CHECK(!options.npu().has_precompiled_model_path() ||
            !io_config.has_input_tensor_names_map())
      << "Sequential fallback with a precompiled model requires positional "
         "input tensors.";
  auto common_options = options;
  common_options.clear_npu();
  common_options.clear_gpu();
  common_options.clear_cpu();
  common_options.clear_webnn();
  if (options.has_npu()) {
    *pending_backends_.emplace_back(common_options).mutable_npu() =
        options.npu();
  }
  if (options.has_gpu()) {
    *pending_backends_.emplace_back(common_options).mutable_gpu() =
        options.gpu();
  }
  if (options.has_cpu()) {
    *pending_backends_.emplace_back(common_options).mutable_cpu() =
        options.cpu();
  }
  return OpenNextBackend(cc);
}

absl::Status InferenceCalculatorLiteRtImpl::OpenRunner(CalculatorContext* cc,
                                                       LiteRtOptions options) {
  use_gpu_ = options.has_gpu();
  auto initialize = [&]() -> absl::Status {
    auto candidate = CreateInferenceRunner(cc, options);
    if (!candidate.ok() && options.sequential_fallback() && options.has_gpu() &&
        options.gpu().cache_options().serialize_program_cache()) {
      ABSL_LOG(WARNING) << "LiteRT GPU initialization with cache failed: "
                        << candidate.status() << ". Retrying without the cache.";
      options.mutable_gpu()->clear_cache_options();
      candidate = CreateInferenceRunner(cc, std::move(options));
    }
    ABSL_ASSIGN_OR_RETURN(auto runner, std::move(candidate));
    ABSL_RETURN_IF_ERROR(
        UpdateIoMapping(cc, runner->GetInputOutputTensorNames()));
    inference_runner_ = std::move(runner);
    return absl::OkStatus();
  };
  if (use_gpu_) {
#if MEDIAPIPE_DISABLE_GPU
    return absl::UnimplementedError("LiteRT GPU support is disabled");
#else
    ABSL_RETURN_IF_ERROR(gpu_helper_.Open(cc));
    if (options.sequential_fallback()) {
      return gpu_helper_.RunInGlContext(initialize);
    }
#endif  // MEDIAPIPE_DISABLE_GPU
  }
  return initialize();
}

absl::Status InferenceCalculatorLiteRtImpl::OpenNextBackend(
    CalculatorContext* cc) {
  absl::Status error = absl::InvalidArgumentError("No accelerator specified");
  while (!pending_backends_.empty()) {
    auto options = std::move(pending_backends_.front());
    pending_backends_.pop_front();
    const char* name = options.has_npu()   ? "NPU"
                       : options.has_gpu() ? "GPU"
                                           : "CPU";
    error = OpenRunner(cc, std::move(options));
    if (error.ok()) {
      selected_backend_ = name;
      reported_backend_ = false;
      break;
    }
    ABSL_LOG(WARNING) << "LiteRT " << name
                      << " initialization failed: " << error;
  }
  return error;
}

absl::StatusOr<std::vector<Tensor>> InferenceCalculatorLiteRtImpl::Process(
    CalculatorContext* cc, const TensorSpan& tensor_span) {
  const AndroidTraceSection selected_trace(
      use_gpu_ && AndroidTraceSection::Enabled()
          ? absl::StrCat("DG GPU selected ", cc->InputTimestamp().Value()).c_str()
          : nullptr);
  auto result = RunInference(cc, tensor_span);
  while (!result.ok() && !pending_backends_.empty() &&
         !InferenceRunnerLiteRt::IsInputFenceFailure(result.status())) {
    ABSL_LOG(WARNING) << "LiteRT " << selected_backend_
                      << " inference failed: " << result.status();
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
    if (gpu_thread_affinity_) {
      gpu_thread_affinity_->Restore();
    }
#endif
    inference_runner_.reset();
    ABSL_RETURN_IF_ERROR(OpenNextBackend(cc));
    result = RunInference(cc, tensor_span);
  }
  if (result.ok() && selected_backend_ != nullptr && !reported_backend_) {
    ABSL_LOG(INFO) << "LiteRT inference backend: " << selected_backend_;
    reported_backend_ = true;
  }
  return result;
}

absl::Status InferenceCalculatorLiteRtImpl::HandleInferenceError(
    CalculatorContext* cc, const absl::Status& status) {
  if (!InferenceRunnerLiteRt::IsInputFenceFailure(status) ||
      !cc->Outputs().HasTag(kDroppedInput)) {
    return status;
  }
  const Timestamp timestamp = cc->InputTimestamp();
  ABSL_LOG_EVERY_N_SEC(WARNING, 5)
      << "LiteRT dropped unready input at " << timestamp.Value() << ": "
      << status;
  cc->Outputs().Tag(kDroppedInput).AddPacket(MakePacket<bool>(true).At(timestamp));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<Tensor>> InferenceCalculatorLiteRtImpl::RunInference(
    CalculatorContext* cc, const TensorSpan& tensor_span) {
  std::vector<Tensor> output_tensors;
#if !MEDIAPIPE_DISABLE_GPU
  if (use_gpu_) {
    ABSL_RETURN_IF_ERROR(gpu_helper_.RunInGlContext([&]() -> absl::Status {
#ifdef __ANDROID__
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
    return output_tensors;
  }
#endif  // !MEDIAPIPE_DISABLE_GPU
  ABSL_ASSIGN_OR_RETURN(output_tensors,
                        inference_runner_->Run(cc, tensor_span));
  return output_tensors;
}

absl::Status InferenceCalculatorLiteRtImpl::Close(CalculatorContext* cc) {
#if defined(__ANDROID__) && !MEDIAPIPE_DISABLE_GPU
  if (gpu_thread_affinity_) {
    gpu_thread_affinity_->Restore();
    gpu_thread_affinity_.reset();
  }
#endif
  inference_runner_.reset();
  pending_backends_.clear();
  selected_backend_ = nullptr;
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<InferenceRunner>>
InferenceCalculatorLiteRtImpl::CreateInferenceRunner(CalculatorContext* cc,
                                                     LiteRtOptions litert) {
  const auto& options = cc->Options<mediapipe::InferenceCalculatorOptions>();
  auto load_model = [&]() -> absl::StatusOr<api2::Packet<TfLiteModelPtr>> {
    if (!litert.sequential_fallback() || !litert.npu().has_precompiled_model_path()) {
      return GetModelAsPacket(cc);
    }
    if (cc->InputSidePackets().HasTag(kNpuModel)) {
      const auto& packet = cc->InputSidePackets().Tag(kNpuModel);
      if (packet.IsEmpty() || !packet.Get<TfLiteModelPtr>()) {
        return absl::UnavailableError("The precompiled NPU model could not be loaded");
      }
      return api2::FromOldPacket(packet).As<TfLiteModelPtr>();
    }
    return TfLiteModelLoader::LoadFromPath(
        cc->GetResources(), litert.npu().precompiled_model_path(), options.try_mmap_model());
  };
  ABSL_ASSIGN_OR_RETURN(auto model_packet, load_model());

  LiteRtSystemHandles system_handles;
  if (cc->Service(kLiteRtService).IsAvailable()) {
    const auto& litert_service = cc->Service(kLiteRtService).GetObject();
    system_handles = litert_service.GetSystemHandles();
    // If dispatch library path is not specified, try to get it from the
    // service.
    if (litert.has_npu() && litert.npu().dispatch_library_path().empty()) {
      litert.mutable_npu()->set_dispatch_library_path(
          litert_service.GetDispatchLibraryPath());
    }
  }
#if MEDIAPIPE_METAL_ENABLED
  void* metal_helper = nullptr;
  MPPMetalHelper* helper = nil;
  if (use_gpu_) {
    helper = [[MPPMetalHelper alloc] initWithCalculatorContext:cc];
    metal_helper = (__bridge void*)helper;
  }
#endif  // MEDIAPIPE_METAL_ENABLED

  auto get_glcontext_fn = [&]() -> std::shared_ptr<mediapipe::GlContext> {
#if MEDIAPIPE_DISABLE_GPU
    return nullptr;
#else
    return use_gpu_ ? gpu_helper_.GetSharedGlContext() : nullptr;
#endif  // MEDIAPIPE_DISABLE_GPU
  };

  std::optional<litert::Options> litert_options;
  // The OP_RESOLVER side packet replaces LiteRT's default builtin op resolver.
  // The system LiteRT runtime is a separate binary and can't take an op
  // resolver, so the OP_RESOLVER side packet is ignored with the system LiteRT
  // runtime.
  //
  // Copies only the ops of the op resolver, not TFLite's default XNNPACK
  // delegate, which would otherwise run on top of the LiteRT accelerators.
  // This copy must outlive InferenceRunnerLiteRt::Create().
  tflite::MutableOpResolver resolver_without_default_delegates;
  if (system_handles.runtime == 0) {
    ABSL_ASSIGN_OR_RETURN(const tflite::MutableOpResolver* op_resolver,
                          GetOpResolver(cc));
    if (op_resolver != nullptr) {
      resolver_without_default_delegates.AddAll(*op_resolver);
      LITERT_ASSIGN_OR_RETURN(litert_options, litert::Options::Create());
      LITERT_RETURN_IF_ERROR(litert::tflite_support::SetOpResolver(
          *litert_options, &resolver_without_default_delegates));
    }
  }

  return InferenceRunnerLiteRt::Create(
      std::move(model_packet), litert,
      options.has_input_output_config() ? &options.input_output_config()
                                        : nullptr,
      memory_manager_, get_glcontext_fn(),
#if defined(__EMSCRIPTEN__)
      /*.webgpu_service=*/nullptr,
#endif  // __EMSCRIPTEN__
#if MEDIAPIPE_METAL_ENABLED
      metal_helper,
#endif  // MEDIAPIPE_METAL_ENABLED
      std::move(litert_options), system_handles);
}

}  // namespace api2
}  // namespace mediapipe
