#include "ggml.h"
#include <algorithm>
#include <thread>
#include <vector>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

// Each worker owns complete rows. Input and output buffers are allocated by Python.
extern "C" EXPORT int pack(int type, const float * input, void * output, int rows, int cols) {
    if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K) ||
        cols <= 0 || cols % 256 || rows <= 0) return 1;
    const auto qt = static_cast<ggml_type>(type);
    ggml_quantize_init(qt);
    std::vector<std::thread> threads;
    const int workers = std::min(rows, 8);
    const auto stride = ggml_row_size(qt, cols);
    for (int i = 0; i < workers; ++i) {
        const int first = rows * i / workers;
        const int count = rows * (i + 1) / workers - first;
        threads.emplace_back([=] {
            ggml_quantize_chunk(qt, input + first * cols, static_cast<char *>(output) +
                                first * stride, 0, count, cols, nullptr);
        });
    }
    for (auto & t : threads) t.join();
    return 0;
}
