"""CPU-only Windows QPC/perf_counter timebase probe; no capture or D3D."""
from __future__ import annotations
import argparse,ctypes,json,math,os,statistics,subprocess,sys,threading,time
from pathlib import Path

TICKS=10_000_000
ROOT=Path(__file__).resolve().parents[1]


def native_qpc_100ns(counter:int,frequency:int)->int:
    if counter<0 or frequency<=0:raise ValueError('Invalid QPC integer')
    return (counter//frequency)*TICKS+((counter%frequency)*TICKS)//frequency


def _sample()->dict:
    if os.name!='nt':raise RuntimeError('Windows QPC probe only')
    kernel=ctypes.windll.kernel32;q=ctypes.c_longlong();f=ctypes.c_longlong()
    if not kernel.QueryPerformanceFrequency(ctypes.byref(f)):raise RuntimeError('QPC frequency unavailable')
    before=time.perf_counter_ns();flt=time.perf_counter()
    if not kernel.QueryPerformanceCounter(ctypes.byref(q)):raise RuntimeError('QPC counter unavailable')
    after=time.perf_counter_ns();native=native_qpc_100ns(q.value,f.value)
    return {'native_100ns':native,'frequency':f.value,'counter':q.value,'before_ns':before,'after_ns':after,
            'float_floor_100ns':int(flt*TICKS),'float_ceil_100ns':math.ceil(flt*TICKS),
            'native_in_ns_bracket':before//100<=native<=after//100,
            'float_floor_in_ns_bracket':before//100<=int(flt*TICKS)<=after//100,
            'float_ceil_in_ns_bracket':(before+99)//100<=math.ceil(flt*TICKS)<=(after+99)//100}


def _readline_bounded(proc,timeout=3):
    done=threading.Event();rows=[]
    def read():
        try:rows.append(proc.stdout.readline(2048))
        finally:done.set()
    threading.Thread(target=read,daemon=True).start()
    if not done.wait(timeout):raise TimeoutError('Owned QPC child response deadline')
    line=rows[0] if rows else b''
    if not line or not line.endswith(b'\n'):raise RuntimeError('Invalid owned QPC child response')
    return json.loads(line)


def child():
    print(json.dumps({'ready':True,'pid':os.getpid(),'parent':os.getppid()}),flush=True)
    for raw in sys.stdin:
        cmd=raw.strip()
        if cmd=='QUIT':return
        if cmd!='SAMPLE':raise ValueError('Invalid local probe command')
        print(json.dumps(_sample()),flush=True)


def run(samples=256,cross=32):
    local=[_sample() for _ in range(samples)];base=Path(sys._base_executable).resolve()
    env=dict(os.environ);env.update({'PYTHONPATH':str(ROOT),'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1'})
    p=subprocess.Popen([str(base),str(Path(__file__).resolve()),'--child'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    outer=[]
    try:
        ready=_readline_bounded(p)
        if ready!={'ready':True,'pid':p.pid,'parent':os.getpid()}:raise RuntimeError('Unexpected exact QPC child identity')
        for i in range(cross):
            before=time.perf_counter_ns();p.stdin.write(b'SAMPLE\n');p.stdin.flush();row=_readline_bounded(p);after=time.perf_counter_ns()
            outer.append({'round':i+1,'parent_before_ns':before,'parent_after_ns':after,'child':row,
                          'native_in_parent_bracket':before//100<=row['native_100ns']<=after//100})
        p.stdin.write(b'QUIT\n');p.stdin.flush();p.stdin.close()
        if p.wait(timeout=3)!=0:raise RuntimeError('Owned QPC child exit failed')
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=1)
    widths=[(x['after_ns']-x['before_ns'])/100 for x in local]
    return {'scope':'CPU-only actual QPC/perf_counter timebase; no capture, WGC helper, D3D or GPU','clock_implementation':time.get_clock_info('perf_counter').implementation,
            'local_frequency_hz':sorted({x['frequency'] for x in local}),'local_samples':samples,
            'local_native_bracket_passes':sum(x['native_in_ns_bracket'] for x in local),
            'local_float_floor_bracket_passes':sum(x['float_floor_in_ns_bracket'] for x in local),
            'local_float_ceil_bracket_passes':sum(x['float_ceil_in_ns_bracket'] for x in local),
            'local_float_floor_max_outside_ticks':max(max(x['before_ns']//100-x['float_floor_100ns'],x['float_floor_100ns']-x['after_ns']//100,0) for x in local),
            'local_float_ceil_max_outside_ticks':max(max((x['before_ns']+99)//100-x['float_ceil_100ns'],x['float_ceil_100ns']-(x['after_ns']+99)//100,0) for x in local),
            'local_bracket_width_ticks_median':statistics.median(widths),'local_bracket_width_ticks_max':max(widths),
            'cross_process_samples':cross,'cross_native_parent_bracket_passes':sum(x['native_in_parent_bracket'] for x in outer),
            'cross_child_native_bracket_passes':sum(x['child']['native_in_ns_bracket'] for x in outer),
            'cross_parent_bracket_width_ticks_median':statistics.median((x['parent_after_ns']-x['parent_before_ns'])/100 for x in outer),
            'cross_rows':outer,
            'interpretation':'Brackets test common QPC epoch/conversion; they do not validate WGC SystemRelativeTime relative to capture end or diagnose historical rejected FRAME.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.child:child();return
    if a.output is None or a.output.exists():p.error('Fresh report output required')
    d=run();tmp=a.output.with_suffix('.tmp');data=(json.dumps(d,indent=2)+'\n').encode()
    with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,a.output);print(json.dumps({k:v for k,v in d.items() if k!='cross_rows'},indent=2))

if __name__=='__main__':main()
