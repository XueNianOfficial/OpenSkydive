#include "strict_qpc_policy.h"
#include <iostream>
int main() {
    using wgc_strict_qpc::Decision;
    unsigned checked=0;
    for (std::uint64_t ready=0; ready<8; ++ready)
      for (std::uint64_t stamp=0; stamp<8; ++stamp)
        for (std::uint64_t begin=0; begin<8; ++begin)
          for (std::uint64_t end=0; end<8; ++end) {
            auto result=wgc_strict_qpc::decide(ready,stamp,begin,end);
            bool expected=ready<=stamp && stamp<=end && ready<=begin && begin<=end;
            if ((result==Decision::accept)!=expected) return 2;
            if (begin>=ready && end>=begin && stamp>end && result!=Decision::frame_after_end) return 3;
            ++checked;
          }
    std::cout << "STRICT_QPC_POLICY_CPU " << checked << " cases passed\n";
    return 0;
}
