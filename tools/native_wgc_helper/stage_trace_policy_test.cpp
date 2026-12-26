#include "stage_trace_policy.h"
#include <iostream>
#include <stdexcept>
int main(){using namespace wgc_stage_p0;unsigned n=0;
  for(std::uint64_t ready: {1000000ULL,50000000000ULL})
    for(std::uint64_t span: {499999ULL,500000ULL,510000ULL,1000000ULL,30000000ULL,30000001ULL})
      for(std::uint64_t elapsed: {0ULL,1ULL,9999ULL,500000ULL,1000000ULL,29500000ULL,30000000ULL}){
        auto x=budget(ready,ready+span,ready+elapsed,reserve_ticks);
        if(x.milliseconds){
          if(x.work_deadline+reserve_ticks!=ready+span||ready+elapsed+x.milliseconds*10000ULL>x.work_deadline||x.milliseconds>2950)return 2;
        }else if(span>reserve_ticks+9999ULL&&span<=max_ready_ticks&&elapsed+9999ULL<span-reserve_ticks)return 3;
        ++n;
      }
  if(budget(100,30000100,99,reserve_ticks).milliseconds||budget(100,30000100,100,0).milliseconds)return 4;
  // Fault injection: a failed event unhook/session close/pool close/reference
  // clear must not reach a normal END/FRAME path, nor execute later operations.
  unsigned closed_cases=0;
  for(int fail_at=0;fail_at<=4;++fail_at){
    int executed=0;bool emitted=false;
    auto step=[&](){++executed;if(executed==fail_at)throw std::runtime_error("mock close failure");};
    try{close_checked_sequence(step,step,step,step);emitted=true;}catch(std::runtime_error const&){}
    if(fail_at==0){if(!emitted||executed!=4)return 5;}
    else if(emitted||executed!=fail_at)return 6;
    ++closed_cases;
  }
  std::cout<<"STAGE_ABSOLUTE_DEADLINE_CPU "<<n<<" cases passed; CHECKED_CLOSE_FAULT_CPU "<<closed_cases<<" cases passed\n";return 0;
}
