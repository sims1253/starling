// The public status query must work while inference owns the runtime lock.
#include "include/starling_ggml.h"
#include "npu/npu_status.hpp"
#include "runtime/graph.hpp"
#include "tiny_granite_fixture.hpp"
#include "trace_test_support.hpp"

#include <chrono>
#include <filesystem>
#include <future>
#include <mutex>
#include <string>

int main() {
    using namespace starling::npu;
    EncoderStatus live, batch;
    if (std::string(live.get()) != "Vulkan GPU (TPU checking)") return 1;
    live.publish(PieceState::Ok, 156);
    batch.used(416);
    if (std::string(live.get()) != "Vulkan GPU (TPU ready, 156f)" || std::string(batch.get()) != "TPU (416f)") return 1;
    live.used(156);
    if (std::string(live.get()) != "TPU (156f)") return 1;
    live.publish(PieceState::Stale);
    batch.publish(PieceState::Missing);
    if (std::string(live.get()) != "Vulkan GPU (TPU stale)" || std::string(batch.get()) != "Vulkan GPU (TPU missing)") return 1;

    SETENV("STARLING_ENGINE", "ggml");
    SETENV("STARLING_GGML_DEVICE", "cpu");
    TinyGraniteFixture fixture(std::filesystem::temp_directory_path() / "starling-accelerator-test.gguf");
    if (!fixture.wrote() || starling_ggml_describe(nullptr) || starling_ggml_abi_version() != 12) return 1;
    const auto path = fixture.path.string();
    auto* model = starling_ggml_load(STARLING_GGML_GRANITE, path.c_str());
    if (!model) return 1;
    std::unique_lock lock(starling::ggml::runtime_mutex());
    auto query = std::async(std::launch::async, starling_ggml_describe, model);
    const bool ready = query.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    lock.unlock();
    const char* status = query.get();
    starling_ggml_free(model);
    if (!ready || !status || std::string(status) != "CPU") return 1;
    std::puts("accelerator_status_test: ok");
    return 0;
}
