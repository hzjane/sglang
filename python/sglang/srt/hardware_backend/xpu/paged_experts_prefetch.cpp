#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
constexpr int max_rows = 3;
constexpr int expert_bits = 10;
constexpr int epoch_shift = max_rows * expert_bits;
constexpr std::uint64_t expert_mask = (1u << expert_bits) - 1;
constexpr std::size_t queue_depth = 3;
thread_local std::string last_error;

void check(ze_result_t status) {
  if (status != ZE_RESULT_SUCCESS)
    throw std::runtime_error("Level Zero status " + std::to_string(status));
}

struct alignas(64) Mailbox {
  alignas(64) std::uint64_t request;
  alignas(64) std::uint64_t ready;
  alignas(64) std::uint64_t ready_source[max_rows];
};

std::uint32_t expert_id(std::uint64_t ticket, int row) {
  return (ticket >> (row * expert_bits)) & expert_mask;
}

// Encode a 16-bit floating score in sortable order and break ties by expert ID.
std::uint32_t score_key(std::uint32_t bits, int expert, int infinity_bits) {
  if ((bits & 0x7fff) == 0)
    bits = 0;
  if ((bits & 0x7fff) > static_cast<std::uint32_t>(infinity_bits))
    return 0;
  auto order = bits & 0x8000 ? (~bits & 0xffff) : (bits | 0x8000);
  return (order << 16) | (0xffff - expert);
}

struct Field {
  const char *host;
  char *scratch;
  std::size_t row_bytes;
};

struct Layer {
  std::vector<Field> fields;
  std::uint32_t num_experts = 0;
  ze_event_handle_t event = nullptr;
  std::uint64_t seen = 0;
  bool pending = false;
};

class Worker {
public:
  Worker(sycl::queue &queue, std::size_t count) : layers(count) {
    auto device = sycl::get_native<backend>(queue.get_device());
    context = sycl::get_native<backend>(queue.get_context());
    try {
      ze_host_mem_alloc_desc_t alloc{};
      alloc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
      alloc.flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED;
      void *buffer = nullptr;
      check(zeMemAllocHost(context, &alloc, count * sizeof(Mailbox),
                           alignof(Mailbox), &buffer));
      mailbox = static_cast<Mailbox *>(buffer);
      std::memset(mailbox, 0, count * sizeof(Mailbox));
      create_copy_list(device);

      ze_event_pool_desc_t pool{};
      pool.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
      pool.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
      pool.count = count;
      check(zeEventPoolCreate(context, &pool, 1, &device, &event_pool));
      for (std::size_t i = 0; i < count; ++i) {
        ze_event_desc_t event{};
        event.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        event.index = i;
        event.signal = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
        event.wait = ZE_EVENT_SCOPE_FLAG_HOST;
        check(zeEventCreate(event_pool, &event, &layers[i].event));
      }
    } catch (...) {
      release();
      throw;
    }
  }

  ~Worker() {
    stop.store(true, std::memory_order_relaxed);
    if (thread.joinable())
      thread.join();
    zeCommandListHostSynchronize(copy, std::numeric_limits<std::uint64_t>::max());
    release();
  }

  void start() { thread = std::thread([this] { poll(); }); }

  std::vector<Layer> layers;
  Mailbox *mailbox = nullptr;
  std::atomic<std::uint64_t> submitted{0};
  std::atomic<std::uint64_t> completed{0};
  std::atomic<int> error{0};

private:
  void create_copy_list(ze_device_handle_t device) {
    std::uint32_t n = 0;
    check(zeDeviceGetCommandQueueGroupProperties(device, &n, nullptr));
    std::vector<ze_command_queue_group_properties_t> groups(n);
    for (auto &group : groups)
      group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    check(zeDeviceGetCommandQueueGroupProperties(device, &n, groups.data()));
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!(groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) ||
          (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
        continue;
      ze_command_queue_desc_t desc{};
      desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      desc.ordinal = i;
      desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      desc.flags = ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY | ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
      check(zeCommandListCreateImmediate(context, device, &desc, &copy));
      return;
    }
    throw std::runtime_error("No copy-only XPU queue available");
  }

  void release() noexcept {
    if (copy)
      zeCommandListDestroy(copy);
    for (auto &layer : layers)
      if (layer.event)
        zeEventDestroy(layer.event);
    if (event_pool)
      zeEventPoolDestroy(event_pool);
    if (mailbox)
      zeMemFree(context, mailbox);
  }

  ze_result_t enqueue(Layer &layer, Mailbox &box, std::uint64_t request) {
    auto status = zeEventHostReset(layer.event);
    auto ready = request & (~std::uint64_t{0} << epoch_shift);
    for (int row = 0; row < max_rows && status == ZE_RESULT_SUCCESS; ++row) {
      auto id = expert_id(request, row);
      if (!id || id > layer.num_experts)
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
      auto expert = id - 1;
      for (const auto &field : layer.fields) {
        status = zeCommandListAppendMemoryCopy(
            copy, field.scratch + row * field.row_bytes,
            field.host + expert * field.row_bytes, field.row_bytes,
            nullptr, 0, nullptr);
        if (status != ZE_RESULT_SUCCESS)
          return status;
      }
      // Publish each row as it finishes. A late final row cannot make an
      // earlier row miss its deadline. The event protects reuse of the rows
      // and of the CPU source words until the last ticket is published.
      ready |= static_cast<std::uint64_t>(id) << (row * expert_bits);
      __atomic_store_n(&box.ready_source[row], ready, __ATOMIC_RELEASE);
      bool last = row + 1 == max_rows || !expert_id(request, row + 1);
      status = zeCommandListAppendMemoryCopy(
          copy, &box.ready, &box.ready_source[row], sizeof(box.ready),
          last ? layer.event : nullptr, 0, nullptr);
      if (last)
        break;
    }
    return status;
  }

  void poll() noexcept {
    using clock = std::chrono::steady_clock;
    auto recent = clock::now();
    std::size_t in_flight = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      bool progress = false;
      for (std::size_t i = 0; i < layers.size(); ++i) {
        auto &layer = layers[i];
        auto request = __atomic_load_n(&mailbox[i].request, __ATOMIC_ACQUIRE);
        if (layer.pending) {
          auto status = zeEventQueryStatus(layer.event);
          if (status == ZE_RESULT_NOT_READY)
            continue;
          if (status != ZE_RESULT_SUCCESS) {
            error.store(status, std::memory_order_relaxed);
            return;
          }
          layer.pending = false;
          --in_flight;
          completed.fetch_add(1, std::memory_order_relaxed);
          progress = true;
        }
        if (in_flight >= queue_depth || request <= layer.seen)
          continue;
        layer.seen = request;
        auto status = enqueue(layer, mailbox[i], request);
        if (status != ZE_RESULT_SUCCESS) {
          error.store(status, std::memory_order_relaxed);
          return;
        }
        layer.pending = true;
        ++in_flight;
        submitted.fetch_add(1, std::memory_order_relaxed);
        progress = true;
      }
      auto now = clock::now();
      if (progress)
        recent = now;
      if (in_flight == 0 && now - recent > std::chrono::milliseconds(2)) {
        std::this_thread::sleep_for(std::chrono::microseconds(30));
      } else if (!progress) {
#if defined(__x86_64__)
        for (int i = 0; i < 128; ++i)
          __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
      }
    }
  }

  std::atomic<bool> stop{false};
  std::thread thread;
  ze_context_handle_t context = nullptr;
  ze_command_list_handle_t copy = nullptr;
  ze_event_pool_handle_t event_pool = nullptr;
};
} // namespace

extern "C" const char *expert_prefetch_error() { return last_error.c_str(); }

extern "C" Worker *expert_prefetch_create(sycl::queue *queue, std::size_t layers) {
  try {
    return new Worker(*queue, layers);
  } catch (const std::exception &e) {
    last_error = e.what();
    return nullptr;
  }
}

extern "C" int expert_prefetch_bind(Worker *worker, std::size_t index,
                                    std::uint32_t experts, std::size_t fields,
                                    const void *const *host, void *const *scratch,
                                    const std::size_t *sizes) {
  try {
    auto &layer = worker->layers.at(index);
    if (!fields || !experts || experts > expert_mask)
      throw std::invalid_argument("Invalid XPU prefetch layer geometry");
    layer.num_experts = experts;
    for (std::size_t i = 0; i < fields; ++i)
      layer.fields.push_back({
          static_cast<const char *>(host[i]), static_cast<char *>(scratch[i]), sizes[i]});
    return 0;
  } catch (const std::exception &e) {
    last_error = e.what();
    return -1;
  }
}

extern "C" int expert_prefetch_start(Worker *worker) {
  try {
    worker->start();
    return 0;
  } catch (const std::exception &e) {
    last_error = e.what();
    return -1;
  }
}

extern "C" void expert_prefetch_stats(Worker *worker, std::uint64_t *submitted,
                                      std::uint64_t *completed, int *error) {
  *submitted = worker->submitted.load(std::memory_order_relaxed);
  *completed = worker->completed.load(std::memory_order_relaxed);
  *error = worker->error.load(std::memory_order_relaxed);
}

extern "C" void expert_prefetch_destroy(Worker *worker) { delete worker; }

extern "C" int expert_prefetch_stage(
    sycl::queue *queue, Worker *worker, int incoming, int outgoing,
    std::uint64_t *epoch, int *ready, const std::uint16_t *logits,
    const int *expert_slot, int top_k, int num_experts, int infinity_bits,
    bool begin) {
  try {
    auto *consume = incoming < 0 ? nullptr : worker->mailbox + incoming;
    auto *publish = outgoing < 0 ? nullptr : worker->mailbox + outgoing;
    constexpr int block = 128;
    queue->parallel_for<class ExpertPrefetchStage>(
        sycl::nd_range<1>(sycl::range<1>(block), sycl::range<1>(block)),
        [=](sycl::nd_item<1> item) {
          int lane = item.get_local_linear_id();
          std::uint64_t selected = 0;
          if (publish) {
            auto group = item.get_group();
            std::array<std::uint32_t, max_rows> local{};
            for (int i = lane; i < num_experts; i += block) {
              if (expert_slot[i] < 0) {
                auto candidate = score_key(logits[i], i, infinity_bits);
                for (auto &score : local) {
                  auto higher = sycl::max(score, candidate);
                  candidate = sycl::min(score, candidate);
                  score = higher;
                }
              }
            }
            std::array<std::uint32_t, max_rows> best{};
            int taken = 0;
            for (auto &score : best) {
              auto candidate = local[taken];
              score = sycl::reduce_over_group(group, candidate,
                                              sycl::maximum<std::uint32_t>());
              taken += candidate == score;
            }
            // Softmax is monotone. Rank the missing candidates against all
            // logits to keep the same top-k cutoff. Each rank fits one field.
            std::uint32_t local_ranks = 0;
            for (int i = lane; i < num_experts; i += block) {
              auto score = score_key(logits[i], i, infinity_bits);
              for (int row = 0; row < max_rows; ++row)
                local_ranks += static_cast<std::uint32_t>(score > best[row])
                               << (row * expert_bits);
            }
            auto ranks =
                sycl::reduce_over_group(group, local_ranks, sycl::plus<std::uint32_t>());
            for (int row = 0; row < max_rows; ++row) {
              int shift = row * expert_bits;
              if (!best[row] || static_cast<int>((ranks >> shift) & expert_mask) >= top_k)
                break;
              auto id = 0x10000 - (best[row] & 0xffff);
              selected |= static_cast<std::uint64_t>(id) << shift;
            }
          }
          if (lane == 0) {
            auto generation = *epoch;
            if (begin) {
              ++generation;
              *epoch = generation;
            }
            // Replays are ordered on the model stream. A later request for
            // these rows can only appear after the preceding gather finished.
            if (selected)
              *reinterpret_cast<volatile std::uint64_t *>(&publish->request) =
                  (generation << epoch_shift) | selected;
            std::uint64_t done = 0;
            if (consume) {
              auto ticket =
                  *reinterpret_cast<volatile const std::uint64_t *>(&consume->ready);
              if ((ticket >> epoch_shift) == generation)
                done = ticket;
            }
            if (selected && done)
              sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            else if (selected)
              sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            else if (done)
              sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            if (consume)
              for (int row = 0; row < max_rows; ++row)
                ready[row] = static_cast<int>(expert_id(done, row)) - 1;
          }
        });
    return 0;
  } catch (const std::exception &e) {
    last_error = e.what();
    return -1;
  }
}
