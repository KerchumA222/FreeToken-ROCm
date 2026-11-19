// Bounded standalone probe against Avalon/ggml's exported CPU vec-dot functions.
// The caller supplies one real packed expert in canonical row-major GGUF order.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "quants.h"

// This internal entry point is exported by the pinned ggml CPU library but is
// not declared by quants.h; dot products rely on its fp16 conversion tables.
extern "C" void ggml_cpu_init(void);

static void hybrid_ggml_init_once() {
  static std::once_flag init_flag;
  std::call_once(init_flag, [] {
    ggml_cpu_init();
    ggml_quantize_init(GGML_TYPE_IQ3_XXS);
  });
}

extern "C" void hybrid_iq3_block_dot(const float* x, const uint8_t* weight,
                                      float* results, uint8_t* q8_bytes) {
  hybrid_ggml_init_once();
  block_q8_K q8{};
  quantize_row_q8_K(x, &q8, QK_K);
  ggml_vec_dot_iq3_xxs_q8_K(QK_K, results + 0, sizeof(float), weight,
                            sizeof(block_iq3_xxs), &q8, sizeof(q8), 1);
  ggml_vec_dot_iq3_xxs_q8_K_generic(QK_K, results + 1, sizeof(float), weight,
                                    sizeof(block_iq3_xxs), &q8, sizeof(q8), 1);
  std::memcpy(q8_bytes, &q8, sizeof(q8));
}

extern "C" void hybrid_iq3_row_dot(const float* x, const uint8_t* weight,
                                    float* results) {
  hybrid_ggml_init_once();
  constexpr int H = 2560;
  std::vector<block_q8_K> q8(H / QK_K);
  quantize_row_q8_K(x, q8.data(), H);
  constexpr size_t weight_bytes = (H / QK_K) * sizeof(block_iq3_xxs);
  constexpr size_t activation_bytes = (H / QK_K) * sizeof(block_q8_K);
  ggml_vec_dot_iq3_xxs_q8_K(H, results + 0, sizeof(float), weight,
                            weight_bytes, q8.data(), activation_bytes, 1);
  ggml_vec_dot_iq3_xxs_q8_K_generic(H, results + 1, sizeof(float), weight,
                                    weight_bytes, q8.data(), activation_bytes,
                                    1);
}

extern "C" void hybrid_iq3_iq4_stages(
    int batch, const float* x, const uint8_t* gate, const uint8_t* up,
    const uint8_t* down, float* gate_values, float* up_values,
    float* activated_values, float* output);

extern "C" void hybrid_iq3_iq4_expert(
    int batch, const float* x, const uint8_t* gate, const uint8_t* up,
    const uint8_t* down, float* output) {
  hybrid_iq3_iq4_stages(batch, x, gate, up, down, nullptr, nullptr, nullptr,
                        output);
}

extern "C" void hybrid_iq3_iq4_stages(
    int batch, const float* x, const uint8_t* gate, const uint8_t* up,
    const uint8_t* down, float* gate_values, float* up_values,
    float* activated_values, float* output) {
  // The standalone wrapper bypasses ggml's normal graph execution path.
  hybrid_ggml_init_once();

  constexpr int H = 2560;
  constexpr int I = 640;
  constexpr int GATE_ROW_BYTES = 980;  // IQ3_XXS: 10 * 98-byte blocks.
  constexpr int DOWN_ROW_BYTES = 360;  // IQ4_NL: 20 * 18-byte blocks.
  constexpr int Q8_K_BYTES = sizeof(block_q8_K) * (H / QK_K);
  constexpr int Q8_0_BYTES = sizeof(block_q8_0) * (I / QK8_0);
  std::vector<uint8_t> q8_hidden(Q8_K_BYTES);
  std::vector<uint8_t> q8_inter(Q8_0_BYTES);
  std::vector<float> activated(I);

  for (int b = 0; b < batch; ++b) {
    const float* xb = x + static_cast<size_t>(b) * H;
    quantize_row_q8_K(xb, q8_hidden.data(), H);
    const uint8_t* gate_row = gate;
    const uint8_t* up_row = up;
    for (int j = 0; j < I; ++j) {
      float g = 0.0f;
      float u = 0.0f;
      ggml_vec_dot_iq3_xxs_q8_K(
          H, &g, sizeof(float), gate_row, GATE_ROW_BYTES,
          q8_hidden.data(), Q8_K_BYTES, 1);
      ggml_vec_dot_iq3_xxs_q8_K(
          H, &u, sizeof(float), up_row, GATE_ROW_BYTES,
          q8_hidden.data(), Q8_K_BYTES, 1);
      if (gate_values != nullptr) {
        gate_values[static_cast<size_t>(b) * I + j] = g;
      }
      if (up_values != nullptr) {
        up_values[static_cast<size_t>(b) * I + j] = u;
      }
      gate_row += GATE_ROW_BYTES;
      up_row += GATE_ROW_BYTES;
      activated[j] = (g / (1.0f + std::exp(-g))) * u;
      if (activated_values != nullptr) {
        activated_values[static_cast<size_t>(b) * I + j] = activated[j];
      }
    }
    quantize_row_q8_0(activated.data(), q8_inter.data(), I);
    const uint8_t* down_row = down;
    float* yb = output + static_cast<size_t>(b) * H;
    for (int j = 0; j < H; ++j) {
      ggml_vec_dot_iq4_nl_q8_0(
          I, yb + j, sizeof(float), down_row, DOWN_ROW_BYTES,
          q8_inter.data(), Q8_0_BYTES, 1);
      down_row += DOWN_ROW_BYTES;
    }
  }
}
