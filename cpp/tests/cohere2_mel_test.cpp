#include "cohere2/mel.hpp"

#include <cmath>
#include <cstdio>

int main() {
    using namespace starling::ggml::cohere2;
    Cohere2Model model;
    auto& fe = model.config.frontend;
    fe.hop_length = fe.n_fft = fe.win_length = 4;
    fe.n_mels = 5;
    fe.preemphasis = 0;
    model.mel_window.assign(4, 1);
    // DC only, interior, Nyquist only, disjoint support and an empty band.
    model.mel_filters = {1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 0, 1,  0, 0, 0};

    // Single impulses give flat spectra. Doubling each amplitude spaces
    // the three valid log energies equally, so sample CMVN gives -1, 0, 1.
    const float pcm[] = {1, 0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 8};
    for (size_t n : {12, 13}) {
        MelFeatures mel;
        compute_mel(model, pcm, n, mel);
        if (mel.n_frames != 4 || mel.valid_frames != 3 || mel.data.size() != 20) return 1;
        for (int t = 0; t < 4; ++t) {
            for (int m = 0; m < 5; ++m) {
                const float expected = t == 3 || m == 4 ? 0 : t - 1;
                if (!(std::abs(mel.data[t * 5 + m] - expected) < 1e-5f)) return 1;
            }
        }
    }
    std::puts("PASS: Cohere mel filter boundaries and padded frames");
}
