// Copyright 2026 The Starling Authors. Apache-2.0.
//
// The model hash of model_fingerprint.hpp from a GGUF file (npu_tool on the
// phone, the tests on the host): ggml's GGUF parser for the metadata and the
// tensor table, then each tensor's bytes hashed directly from a read-only
// mapping (falling back to buffered reads on platforms without mmap).
#include "gguf_fingerprint.hpp"

#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define STARLING_HAVE_MMAP 1
#endif

namespace starling::npu {

namespace {

// The encoder metadata, normalized as ModelLoader reads it (model_loader.cpp:
// integers to int64, floats to double, strings; booleans skipped).
bool gguf_encoder_meta(const gguf_context* g, NamePredicate is_key, std::vector<EncoderMeta>& out, std::string& err) {
    for (int64_t i = 0; i < gguf_get_n_kv(g); ++i) {
        const std::string key = gguf_get_key(g, i);
        if (!is_key(key)) continue;
        EncoderMeta m;
        m.key = key;
        switch (gguf_get_kv_type(g, i)) {
            case GGUF_TYPE_UINT8: m.i = gguf_get_val_u8(g, i); break;
            case GGUF_TYPE_INT8: m.i = gguf_get_val_i8(g, i); break;
            case GGUF_TYPE_UINT16: m.i = gguf_get_val_u16(g, i); break;
            case GGUF_TYPE_INT16: m.i = gguf_get_val_i16(g, i); break;
            case GGUF_TYPE_UINT32: m.i = gguf_get_val_u32(g, i); break;
            case GGUF_TYPE_INT32: m.i = gguf_get_val_i32(g, i); break;
            case GGUF_TYPE_UINT64: m.i = (int64_t)gguf_get_val_u64(g, i); break;
            case GGUF_TYPE_INT64: m.i = gguf_get_val_i64(g, i); break;
            case GGUF_TYPE_FLOAT32: m.kind = 'f'; m.f = gguf_get_val_f32(g, i); break;
            case GGUF_TYPE_FLOAT64: m.kind = 'f'; m.f = gguf_get_val_f64(g, i); break;
            case GGUF_TYPE_STRING: m.kind = 's'; m.s = gguf_get_val_str(g, i); break;
            case GGUF_TYPE_ARRAY:
                err = "encoder metadata " + key + " is an array (not covered by the model hash)";
                return false;
            default: continue;   // bool: ModelLoader does not read it
        }
        out.push_back(std::move(m));
    }
    return true;
}

#if defined(STARLING_HAVE_MMAP)
struct MappedFile {
    int fd = -1;
    void* ptr = nullptr;
    size_t size = 0;

    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        size = (size_t)st.st_size;
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            size = 0;
            return false;
        }
        ptr = p;
        ::madvise(ptr, size, MADV_SEQUENTIAL);
        return true;
    }

    ~MappedFile() {
        if (ptr) {
            ::madvise(ptr, size, MADV_DONTNEED);
            ::munmap(ptr, size);
        }
        if (fd >= 0) ::close(fd);
    }
};
#endif

}  // namespace

bool gguf_model_hash(const std::string& path, uint64_t& hash, std::string& err) {
    ggml_context* meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &meta;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), params), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> hold(meta, ggml_free);
    if (!g || !meta) {
        err = "not a readable GGUF file: " + path;
        return false;
    }
    const int64_t arch = gguf_find_key(g.get(), "general.architecture");
    const bool parakeet = arch >= 0 && gguf_get_kv_type(g.get(), arch) == GGUF_TYPE_STRING &&
                          std::string(gguf_get_val_str(g.get(), arch)) == "parakeet_tdt";
    std::vector<EncoderMeta> enc_meta;
    if (!gguf_encoder_meta(g.get(), parakeet ? is_parakeet_encoder_key : is_qwen3_encoder_key, enc_meta, err)) {
        err += " (" + path + ")";
        return false;
    }
    const uint64_t data0 = gguf_get_data_offset(g.get());
    const NamePredicate is_tensor = parakeet ? is_parakeet_encoder_tensor : is_qwen3_encoder_tensor;

#if defined(STARLING_HAVE_MMAP)
    MappedFile mf;
    if (mf.open(path)) {
        struct Item {
            EncoderTensor et;
            const uint8_t* ptr = nullptr;
        };
        std::vector<Item> items;
        uint64_t total_bytes = 0;
        const int64_t n_tensors = gguf_get_n_tensors(g.get());
        for (int64_t i = 0; i < n_tensors; ++i) {
            const std::string name = gguf_get_tensor_name(g.get(), i);
            if (!is_tensor(name)) continue;
            const ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
            if (!t) {
                err = "cannot read " + name + " (" + path + ")";
                return false;
            }
            const uint64_t off = data0 + gguf_get_tensor_offset(g.get(), i);
            const uint64_t n = ggml_nbytes(t);
            if (off > mf.size || n > mf.size - off) {
                err = "cannot read " + name + " (" + path + ")";
                return false;
            }
            Item it;
            it.et.name = name;
            it.et.type = (uint32_t)t->type;
            for (int d = 0; d < 4; ++d) it.et.ne[d] = (uint64_t)t->ne[d];
            it.et.nbytes = n;
            it.ptr = static_cast<const uint8_t*>(mf.ptr) + off;
            total_bytes += n;
            items.push_back(std::move(it));
        }
        if (items.empty()) {
            err = std::string(parakeet ? "no encoder tensors (encoder.*, joint.enc.*)"
                                       : "no audio-encoder tensors (enc.*, proj.*)") +
                  " (" + path + ")";
            return false;
        }
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned nt = (total_bytes >= (8u << 20) && items.size() >= 8 && hw > 1) ? std::min(hw, 4u) : 1u;
        if (nt > 1) {
            std::atomic<size_t> next{0};
            std::vector<std::thread> threads;
            threads.reserve(nt - 1);
            auto worker = [&] {
                for (;;) {
                    const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= items.size()) break;
                    items[idx].et.data_hash = xxh64(items[idx].ptr, items[idx].et.nbytes);
                }
            };
            for (unsigned t = 1; t < nt; ++t) threads.emplace_back(worker);
            worker();
            for (auto& th : threads) th.join();
        } else {
            for (auto& it : items) it.et.data_hash = xxh64(it.ptr, it.et.nbytes);
        }
        std::vector<EncoderTensor> ts;
        ts.reserve(items.size());
        for (auto& it : items) ts.push_back(std::move(it.et));
        hash = qwen3_encoder_digest(std::move(ts), std::move(enc_meta));
        return true;
    }
#endif

    std::ifstream f(path, std::ios::binary);
    f.seekg(0, std::ios::end);
    const uint64_t file_size = f ? (uint64_t)f.tellg() : 0;
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<std::string> names;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); ++i) names.emplace_back(gguf_get_tensor_name(g.get(), i));
    std::vector<uint8_t> buf;
    TensorLookup read = [&](const std::string& name) -> const ggml_tensor* {
        const int64_t id = gguf_find_tensor(g.get(), name.c_str());
        ggml_tensor* t = id < 0 ? nullptr : ggml_get_tensor(meta, name.c_str());
        if (!t) return nullptr;
        const uint64_t off = data0 + gguf_get_tensor_offset(g.get(), id), n = ggml_nbytes(t);
        if (off > file_size || n > file_size - off) return nullptr;
        buf.resize(n);
        f.clear();
        f.seekg((std::streamoff)off);
        if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)n)) return nullptr;
        t->data = buf.data();
        return t;
    };
    const bool ok = parakeet ? parakeet_model_hash(names, read, enc_meta, hash, err)
                             : qwen3_model_hash(names, read, enc_meta, hash, err);
    if (!ok) {
        err += " (" + path + ")";
        return false;
    }
    return true;
}

}  // namespace starling::npu
