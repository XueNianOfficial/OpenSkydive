#pragma once
// Pure CPU policy shared by the opt-in strict WGC helper build and its test.
// This aligns emitted FRAME timestamps with Python's original strict bound.
#include <cstdint>

namespace wgc_strict_qpc {
enum class Decision { accept, begin_before_ready, end_before_begin, frame_before_ready, frame_after_end };
constexpr Decision decide(std::uint64_t ready, std::uint64_t stamp,
                          std::uint64_t begin, std::uint64_t end) noexcept {
    if (begin < ready) return Decision::begin_before_ready;
    if (end < begin) return Decision::end_before_begin;
    if (stamp < ready) return Decision::frame_before_ready;
    if (stamp > end) return Decision::frame_after_end;
    return Decision::accept;
}
static_assert(decide(100,100,100,100)==Decision::accept);
static_assert(decide(100,101,100,100)==Decision::frame_after_end);
static_assert(decide(100,99,100,100)==Decision::frame_before_ready);
static_assert(decide(100,100,99,100)==Decision::begin_before_ready);
static_assert(decide(100,100,101,100)==Decision::end_before_begin);
}
