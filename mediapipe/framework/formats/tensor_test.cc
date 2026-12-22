#include "mediapipe/framework/formats/tensor.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "mediapipe/framework/memory_manager.h"
#include "mediapipe/framework/port.h"  // IWYU pragma: keep
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/gpu/multi_pool.h"
#if !MEDIAPIPE_DISABLE_GPU
#include "mediapipe/gpu/gl_context.h"  // IWYU pragma: keep
#endif

namespace mediapipe {

TEST(General, TestDimensions) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4});
  EXPECT_EQ(t1.shape().num_elements(), 1 * 2 * 3 * 4);

  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape{4, 3, 2, 3});
  EXPECT_EQ(t2.shape().num_elements(), 4 * 3 * 2 * 3);
}

TEST(General, TestDataTypes) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4});
  EXPECT_EQ(t1.bytes(), t1.shape().num_elements() * sizeof(float));

  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape{4, 3, 2, 3});
  EXPECT_EQ(t2.bytes(), t2.shape().num_elements() * 2);

  Tensor t_char(Tensor::ElementType::kChar, Tensor::Shape{4});
  EXPECT_EQ(t_char.bytes(), t_char.shape().num_elements() * sizeof(char));

  Tensor t_bool(Tensor::ElementType::kBool, Tensor::Shape{2, 3});
  EXPECT_EQ(t_bool.bytes(), t_bool.shape().num_elements() * sizeof(bool));

  Tensor t_int64(Tensor::ElementType::kInt64, Tensor::Shape{2, 3});
  EXPECT_EQ(t_int64.bytes(), t_int64.shape().num_elements() * sizeof(int64_t));
}

TEST(General, TestDynamic) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape({1, 2, 3, 4}, true));
  EXPECT_EQ(t1.shape().num_elements(), 1 * 2 * 3 * 4);
  EXPECT_TRUE(t1.shape().is_dynamic);

  std::vector<int> t2_dims = {4, 3, 2, 3};
  Tensor t2(Tensor::ElementType::kFloat16, Tensor::Shape(t2_dims, true));
  EXPECT_EQ(t2.shape().num_elements(), 4 * 3 * 2 * 3);
  EXPECT_TRUE(t2.shape().is_dynamic);
}

TEST(Cpu, TestMemoryAllocation) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3});
  auto v1 = t1.GetCpuWriteView();
  float* f1 = v1.buffer<float>();
  EXPECT_NE(f1, nullptr);
}

TEST(Cpu, TestAlignedMemoryAllocation) {
  for (int i = 0; i < 8; ++i) {
    const int alignment_bytes = sizeof(void*) << i;
    Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3},
              /*memory_manager=*/nullptr, alignment_bytes);
    auto v1 = t1.GetCpuWriteView();
    void* data_ptr = v1.buffer<void>();
    EXPECT_EQ(reinterpret_cast<uintptr_t>(data_ptr) % alignment_bytes, 0);
    memset(data_ptr, 0, t1.bytes());
  }
}

#if !MEDIAPIPE_METAL_ENABLED
// XNNPACK kernels may read up to 16 bytes (XNN_EXTRA_BYTES) past the end of a
// tensor that is passed to the runtime without a copy, so malloc-backed CPU
// buffers are padded with zeroed bytes.
TEST(Cpu, CpuBufferIsPaddedWithZeroedBytes) {
  constexpr int kPaddingBytes = 16;
  for (const int alignment_bytes : {0, 64}) {
    Tensor tensor(Tensor::ElementType::kUInt8, Tensor::Shape{1, 320, 320, 3},
                  /*memory_manager=*/nullptr, alignment_bytes);
    auto view = tensor.GetCpuWriteView();
    uint8_t* buffer = view.buffer<uint8_t>();
    ASSERT_NE(buffer, nullptr);
    memset(buffer, 0xFF, tensor.bytes());
    for (int i = 0; i < kPaddingBytes; ++i) {
      EXPECT_EQ(buffer[tensor.bytes() + i], 0)
          << "alignment=" << alignment_bytes << " padding byte " << i;
    }
  }
}
#endif  // !MEDIAPIPE_METAL_ENABLED

TEST(Cpu, TestTensorMove) {
  Tensor t1(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3},
            Tensor::QuantizationParameters(0.5, 127));
  void* p1 = t1.GetCpuWriteView().buffer<float>();
  EXPECT_NE(p1, nullptr);
  Tensor t2(std::move(t1));
  EXPECT_NE(t2.bytes(), 0);
  EXPECT_EQ(t1.bytes(), 0);  // NOLINT
  void* p2 = t2.GetCpuWriteView().buffer<float>();
  EXPECT_EQ(p1, p2);
  EXPECT_EQ(t1.quantization_parameters().scale,
            t2.quantization_parameters().scale);
  EXPECT_EQ(t1.quantization_parameters().zero_point,
            t2.quantization_parameters().zero_point);
}

TEST(Cpu, TestViewMove) {
  Tensor t(Tensor::ElementType::kFloat32, Tensor::Shape{4, 3, 2, 3});
  auto v1 = t.GetCpuWriteView();
  auto p1 = v1.buffer<float>();
  EXPECT_NE(p1, nullptr);
  Tensor::CpuWriteView v2(std::move(v1));
  auto p2 = v2.buffer<float>();
  EXPECT_EQ(p1, p2);
  EXPECT_EQ(v1.buffer<float>(), nullptr);  // NOLINT
}

TEST(Cpu, TryReadViewReportsUnwrittenTensor) {
  Tensor tensor(Tensor::ElementType::kFloat32, Tensor::Shape{2});
  EXPECT_EQ(tensor.TryGetCpuReadView().status().code(),
            absl::StatusCode::kFailedPrecondition);
  {
    auto write = tensor.GetCpuWriteView();
    write.buffer<float>()[0] = 0.25f;
  }
  auto read = tensor.TryGetCpuReadView();
  ASSERT_TRUE(read.ok()) << read.status();
  EXPECT_EQ(read->buffer<float>()[0], 0.25f);
}

TEST(Cpu, ReadOnlyStorageSurvivesTensorMove) {
  auto storage = std::make_shared<std::array<float, 2>>(
      std::array<float, 2>{0.25f, 0.75f});
  std::weak_ptr<const void> owner = storage;
  const float* address = storage->data();
  Tensor source(Tensor::ElementType::kFloat32, Tensor::Shape{2});
  source.SetReadOnlyCpuBuffer(
      std::shared_ptr<const void>(std::move(storage), address));
  {
    Tensor moved(std::move(source));
    ASSERT_FALSE(owner.expired());
    {
      auto view = moved.GetCpuReadView();
      EXPECT_EQ(view.buffer<float>(), address);
    }
    std::array<float, 2> copied{};
    EXPECT_TRUE(moved.CopyToCpuBuffer(copied.data(), sizeof(copied)).ok());
    EXPECT_EQ(copied, (std::array<float, 2>{0.25f, 0.75f}));
  }
  EXPECT_TRUE(owner.expired());
}

TEST(TensorCpuPoolTest, DestroyedTensorReturnsBufferToPoolAndIsReused) {
#if MEDIAPIPE_METAL_ENABLED
  GTEST_SKIP() << "Metal-compatible tensors use page-aligned virtual memory";
#endif
  MemoryManager mm(/*cpu_buffer_pool_capacity=*/2);
  void* first_ptr = nullptr;
  {
    Tensor t(Tensor::ElementType::kFloat32, Tensor::Shape{16}, &mm);
    auto view = t.GetCpuWriteView();
    first_ptr = view.buffer<float>();
    ASSERT_NE(first_ptr, nullptr);
  }  // t destroyed here -> buffer returned to pool (simulates packet release).
  Tensor t2(Tensor::ElementType::kFloat32, Tensor::Shape{16}, &mm);
  auto view2 = t2.GetCpuWriteView();
  EXPECT_EQ(view2.buffer<float>(), first_ptr);  // same buffer reused
  // Prove the match came from the pool (a real cache hit), not allocator luck:
  // the second allocation must have been served from the free-list.
  EXPECT_EQ(mm.GetCpuBufferPool()->stats().hits, 1);
}

TEST(TensorCpuPoolTest, NullPoolDisabledIsUnchanged) {
  MemoryManager mm(/*cpu_buffer_pool_capacity=*/0);
  EXPECT_EQ(mm.GetCpuBufferPool(), nullptr);
  Tensor t(Tensor::ElementType::kFloat32, Tensor::Shape{16}, &mm);
  auto view = t.GetCpuWriteView();
  EXPECT_NE(view.buffer<float>(), nullptr);  // allocates normally, no crash
}

TEST(General, PreferAhwbHasNoEffectIfAhwbsAreNotSupported) {
  MemoryManager memory_manager(kDefaultMultiPoolOptions, /*prefer_ahwb=*/true);
  for (int n = 0; n < 2; ++n) {
    Tensor tensor(Tensor::ElementType::kFloat32, Tensor::Shape{1, 2, 3, 4},
                  &memory_manager);
    {
      auto view = tensor.GetCpuWriteView();
      EXPECT_NE(view.buffer<float>(), nullptr);
    }
    {
      auto view = tensor.GetCpuReadView();
      EXPECT_NE(view.buffer<float>(), nullptr);
    }
    EXPECT_FALSE(tensor.ready_as_ahwb());
  }
}

#if MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31
TEST(TensorGlBufferPoolTest, ReusesReleasedBufferAcrossSharedContexts) {
  auto producer = GlContext::Create(nullptr, /*create_thread=*/true);
  if (!producer.ok()) GTEST_SKIP() << producer.status();
  const auto& context = *producer;
  if (context->gl_major_version() < 3 ||
      (context->gl_major_version() == 3 && context->gl_minor_version() < 1)) {
    GTEST_SKIP() << "OpenGL ES 3.1 is required";
  }
  auto reader_a = GlContext::Create(*context, /*create_thread=*/true);
  auto reader_b = GlContext::Create(*context, /*create_thread=*/true);
  ASSERT_TRUE(reader_a.ok()) << reader_a.status();
  ASSERT_TRUE(reader_b.ok()) << reader_b.status();

  using Storage = Tensor::OpenGlBufferStorage;
  const Tensor::Shape shape{4};
  auto first = std::make_unique<Tensor>(Tensor::ElementType::kFloat32, shape);
  const std::array<float, 4> input{0, 0.25f, 0.5f, 1};
  GLuint first_name = 0;
  context->Run([&] {
    auto view = first->GetOpenGlBufferWriteView(Storage::kPooled);
    first_name = view.name();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, first_name);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, first->bytes(), input.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  });
  ASSERT_NE(first_name, 0);
  for (auto* reader : {reader_a->get(), reader_b->get()}) {
    reader->Run([&] {
      auto view = first->GetOpenGlBufferReadView();
      EXPECT_EQ(view.name(), first_name);
      glBindBuffer(GL_COPY_READ_BUFFER, view.name());
      const void* data = glMapBufferRange(GL_COPY_READ_BUFFER, 0,
                                          first->bytes(), GL_MAP_READ_BIT);
      ASSERT_NE(data, nullptr);
      EXPECT_EQ(std::memcmp(data, input.data(), first->bytes()), 0);
      EXPECT_EQ(glUnmapBuffer(GL_COPY_READ_BUFFER), GL_TRUE);
      glBindBuffer(GL_COPY_READ_BUFFER, 0);
    });
  }

  Tensor second(Tensor::ElementType::kFloat32, shape);
  context->Run([&] {
    auto view = second.GetOpenGlBufferWriteView(Storage::kPooled);
    EXPECT_NE(view.name(), first_name);
  });

  first.reset();
  (*reader_a)->Run([] { glFinish(); });
  (*reader_b)->Run([] { glFinish(); });
  context->Run([&] {
    glFinish();
    Tensor next(Tensor::ElementType::kFloat32, shape);
    auto view = next.GetOpenGlBufferWriteView(Storage::kPooled);
    EXPECT_EQ(view.name(), first_name);
  });
}
#endif  // MEDIAPIPE_OPENGL_ES_VERSION >= MEDIAPIPE_OPENGL_ES_31

}  // namespace mediapipe

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
