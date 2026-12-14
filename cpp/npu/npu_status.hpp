// Copyright 2026 The Starling Authors. Apache-2.0.
//
// Why a TPU piece of a loaded model runs (or does not): the engine reports
// each piece's state here. Problems the user can fix (an artifact compiled
// for older TPU firmware or by an older exporter) are logged once per process
// (logcat tag "StarlingNpu" on Android, and stderr), and every state is
// written to status-<piece>-<hash16>.txt in each existing STARLING_NPU_DIR
// directory: scripts/npu/npu_compile_all.sh reads those files to compile
// exactly what the loaded models need ("missing" / "stale").
#pragma once

#include "encoder_contract.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace starling::npu {

enum class PieceState { Ok, Missing, Stale, Error };

// Shared by the setup worker and its engine. Readers never touch the
// future, runtime lock, or mutable diagnostics. Every label has static lifetime.
class EncoderStatus {
public:
    const char* get() const noexcept { return label_.load(std::memory_order_relaxed); }

    void publish(PieceState state, uint32_t rows = 0) noexcept {
        switch (state) {
            case PieceState::Missing: label_ = "Vulkan GPU (TPU missing)"; break;
            case PieceState::Stale:   label_ = "Vulkan GPU (TPU stale)"; break;
            case PieceState::Error:   label_ = "Vulkan GPU (TPU error)"; break;
            case PieceState::Ok:
                label_ = rows == kParakeetTpuLiveRows ? "Vulkan GPU (TPU ready, 156f)" :
                         rows == kParakeetTpuRows ? "Vulkan GPU (TPU ready, 416f)" : "Vulkan GPU (TPU ready)";
                break;
        }
    }

    void used(uint32_t rows = 0) noexcept {
        label_ = rows == kParakeetTpuLiveRows ? "TPU (156f)" : rows == kParakeetTpuRows ? "TPU (416f)" : "TPU";
    }

private:
    std::atomic<const char*> label_{"Vulkan GPU (TPU checking)"};
};

// piece: "qwen3-asr-enc" or "parakeet-enc".
// model_hash: the artifact's model hash (names the artifact and the status
// file); gguf: the GGUF file the engine loaded (where the compile script can
// fetch it from, if the host has no copy).
// model: what the compile script needs to narrow its search for that GGUF,
// as space-separated key=value pairs (e.g. "arch=qwen3 hd=1024").
void report_piece(const std::string& piece, uint64_t model_hash, const std::string& gguf, const std::string& model,
                  PieceState state, const std::string& message);

// Whether this device has the TPU runtime, without loading it: the firmware
// lists libedgetpu_litert.so among its public vendor libraries.
bool tpu_present();

// STARLING_NPU_DIR, else STARLING_FAST_CACHE_DIR (':'-separated).
std::string npu_dirs();

}  // namespace starling::npu
