#pragma once
// Pure integer absolute-deadline policy for optional stage-trace P0.
#include <cstdint>
namespace wgc_stage_p0 {
constexpr std::uint64_t ticks_per_second=10000000ULL;
constexpr std::uint64_t reserve_ticks=500000ULL; // 50ms inside original READY deadline
constexpr std::uint64_t max_ready_ticks=3*ticks_per_second;
constexpr unsigned max_records=1024, max_generation_records=128;
struct Budget {std::uint64_t work_deadline; unsigned milliseconds;};
constexpr Budget budget(std::uint64_t ready,std::uint64_t absolute,std::uint64_t now,std::uint64_t reserve) noexcept {
    if (reserve!=reserve_ticks || absolute<=ready || absolute-ready>max_ready_ticks ||
        absolute<=reserve || now<ready) return {0,0};
    const auto work=absolute-reserve;
    if (work<=ready || now>=work) return {work,0};
    return {work,static_cast<unsigned>((work-now)/10000ULL)};
}
// A normal close is a checked sequence. If any operation throws, the caller
// must not record session_close END or emit FRAME; destructor cleanup is only best effort.
template<class RemoveHook,class CloseSession,class ClosePool,class ClearRefs>
void close_checked_sequence(RemoveHook remove,CloseSession session,ClosePool pool,ClearRefs clear) {
    remove();session();pool();clear();
}
static_assert(budget(1000000,31000000,1000000,reserve_ticks).milliseconds==2950);
static_assert(budget(1000000,31000000,30500000,reserve_ticks).milliseconds==0);
static_assert(budget(1000000,31000001,1000000,reserve_ticks).milliseconds==0);
}
