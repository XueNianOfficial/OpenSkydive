"""Reviewed C1 launcher and Windows owned-job hard deadline.

Default is read-only review description. No browser API imports here.
A future authorized launch runs ONLY a newly-created suspended child assigned
to a fresh named Job before resume. The Job has KILL_ON_JOB_CLOSE and no
breakaway flags. Never enumerate/kill a browser by name or touch another job.
"""

import argparse
import ctypes
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from ctypes import wintypes as W

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL_SHA="d78294ed77816d4c7e5bc8103b0a312a8a0a2ab675404d8fdfdd09148eea6726"
REVIEW_SCHEMA="openskydive.c1-exact-review.v1"
BATCH_SCHEMA="openskydive.causal-headless-qualification-batch.v1"
BINDING_SCHEMA="openskydive.c1-owned-artifact-binding.v1"
MAX_GZIP=8*1024*1024
MAX_JSON=64*1024*1024
REVIEW_PATHS={
    "openskydive/duplex/causal_headless_board.html",
    "openskydive/duplex/causal_headless_controls.py",
    "openskydive/duplex/causal_headless_evidence.py",
    "openskydive/duplex/causal_headless_supervisor.py",
    "research/DUPLEX_CAUSAL_HEADLESS_PROTOCOL.md",
    "research/DUPLEX_CAUSAL_HEADLESS_CANDIDATE.md",
    "research/duplex_causal_headless_protocol_v1.json",
    "tests/test_causal_headless_qualification.py",
}
JOB_PREFIX="Local\\OpenSkydive-C1-"
JOB_NAME=re.compile(re.escape(JOB_PREFIX)+r"[0-9a-f]{32}\Z")


def installed_edge():
    # Windows system installation only; no browser download, PATH search,
    # user-profile probing or connection to an already-running browser.
    for key in ("ProgramFiles(x86)","ProgramFiles"):
        root=os.environ.get(key)
        if root:
            p=Path(root)/"Microsoft"/"Edge"/"Application"/"msedge.exe"
            if p.is_file():return p.resolve()
    raise FileNotFoundError("existing system Microsoft Edge required; no download")


def _git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args])


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(obj):
    return _sha(json.dumps(obj,sort_keys=True,separators=(",",":"),
                           ensure_ascii=False,allow_nan=False).encode("utf-8"))


def strict_json(data):
    def object_pairs(pairs):
        out={}
        for key,value in pairs:
            if key in out:raise ValueError("duplicate JSON field")
            out[key]=value
        return out
    def bad(_):
        raise ValueError("nonfinite JSON")
    return json.loads(data,object_pairs_hook=object_pairs,parse_constant=bad)


def hex_identity(value,length):
    return type(value) is str and len(value)==length and all(c in "0123456789abcdef" for c in value)


def validate_review_identity(reviewed):
    if not (type(reviewed) is dict and set(reviewed)=={"schema","commit","branch","base_main","files","edge_sha256","edge_size"}
            and reviewed["schema"]==REVIEW_SCHEMA and hex_identity(reviewed["commit"],40)
            and hex_identity(reviewed["base_main"],40) and type(reviewed["branch"]) is str
            and reviewed["branch"].startswith("research/gpt62-05-causal-dispatch-headless-")
            and type(reviewed["files"]) is dict and set(reviewed["files"])==REVIEW_PATHS
            and all(hex_identity(v,64) for v in reviewed["files"].values())
            and hex_identity(reviewed["edge_sha256"],64)
            and type(reviewed["edge_size"]) is int and reviewed["edge_size"]>0):
        raise ValueError("invalid exact review identity")


def expected_execution(reviewed,nonce):
    validate_review_identity(reviewed)
    if not hex_identity(nonce,32):raise ValueError("invalid parent run nonce")
    return {"reviewed_commit":reviewed["commit"],"review_manifest_sha256":canonical_digest(reviewed),
            "edge_sha256":reviewed["edge_sha256"],"owned_job_membership_verified":True,"run_nonce":nonce}


def decode_final_artifact(raw):
    if type(raw) is not bytes or not 0<len(raw)<=MAX_GZIP or raw[:2]!=bytes((31,139)):
        raise ValueError("formal replay requires bounded raw gzip artifact")
    with gzip.GzipFile(fileobj=io.BytesIO(raw),mode="rb") as gz:
        payload=gz.read(MAX_JSON+1)
    if len(payload)>MAX_JSON:raise ValueError("oversize qualification artifact")
    return strict_json(payload)


def artifact_binding(raw,reviewed,nonce,planned_runs,checkpoint=None):
    """Exact final child bytes and canonical batch; checkpoint admitted by parent."""
    batch=decode_final_artifact(raw)
    if not (type(batch) is dict and set(batch)=={"schema","protocol_sha256","rows","execution"}
            and batch["schema"]==BATCH_SCHEMA and batch["protocol_sha256"]==PROTOCOL_SHA
            and batch["execution"]==expected_execution(reviewed,nonce)
            and batch["execution"].get("owned_job_membership_verified") is True
            and type(batch["rows"]) is list and 0<len(batch["rows"])<=len(planned_runs)):
        raise ValueError("artifact does not match parent review/nonce")
    rows=batch["rows"]
    if not all(type(row) is dict and row.get("protocol_sha256")==PROTOCOL_SHA for row in rows):
        raise ValueError("invalid final row identity")
    if [row.get("run") for row in rows]!=list(planned_runs[:len(rows)]):
        raise ValueError("final owned run must be an ordered planned prefix")
    binding={"schema":BINDING_SCHEMA,"run_nonce":nonce,"protocol_sha256":PROTOCOL_SHA,
             "reviewed_commit":reviewed["commit"],"review_manifest_sha256":canonical_digest(reviewed),
             "edge_sha256":reviewed["edge_sha256"],"artifact_sha256":_sha(raw),
             "artifact_bytes":len(raw),"batch_sha256":canonical_digest(batch),"rows":len(rows)}
    if checkpoint is not None:
        if type(checkpoint) is not bytes or not 0<len(checkpoint)<=MAX_JSON:
            raise ValueError("missing/bounded append-only checkpoint")
        lines=checkpoint.splitlines()
        if len(lines)!=len(rows) or canonical_digest([strict_json(line) for line in lines])!=canonical_digest(rows):
            raise ValueError("final artifact differs from append-only owned checkpoint rows")
        binding.update(checkpoint_sha256=_sha(checkpoint),checkpoint_bytes=len(checkpoint))
    return batch,binding


def normal_owned_cleanup(receipt):
    return (type(receipt) is dict and receipt.get("status")=="clean_exit" and receipt.get("reason")=="child_exit"
            and type(receipt.get("child_exit_code")) is int and receipt["child_exit_code"]==0
            and receipt.get("forced_cleanup") is False and receipt.get("owned_job_empty") is True
            and type(receipt.get("owned_processes_before_cleanup")) is int and receipt["owned_processes_before_cleanup"]==0
            and type(receipt.get("owned_processes_remaining")) is int and receipt["owned_processes_remaining"]==0
            and receipt.get("deadline_seconds")==360 and receipt.get("cleanup_reserve_seconds")==5)


def bind_clean_exit(receipt,raw,checkpoint,reviewed,nonce,planned_runs):
    if not normal_owned_cleanup(receipt) or "binding" in receipt:
        raise ValueError("parent did not certify normal owned exit")
    if type(checkpoint) is not bytes:
        raise ValueError("missing append-only owned checkpoint")
    _,binding=artifact_binding(raw,reviewed,nonce,planned_runs,checkpoint)
    return {**receipt,"binding":binding}


def verify_bound_artifact(raw,reviewed,receipt,planned_runs,checkpoint=None):
    if not normal_owned_cleanup(receipt):raise ValueError("supervisor did not certify normal owned cleanup")
    binding=receipt.get("binding")
    if not (type(binding) is dict and set(binding)=={"schema","run_nonce","protocol_sha256","reviewed_commit",
            "review_manifest_sha256","edge_sha256","artifact_sha256","artifact_bytes","batch_sha256","rows",
            "checkpoint_sha256","checkpoint_bytes"} and hex_identity(binding["checkpoint_sha256"],64)
            and type(binding["checkpoint_bytes"]) is int and 0<binding["checkpoint_bytes"]<=MAX_JSON):
        raise ValueError("missing parent-owned artifact binding")
    batch,expected=artifact_binding(raw,reviewed,binding["run_nonce"],planned_runs,checkpoint)
    if any(binding.get(k)!=v for k,v in expected.items()) or type(binding["artifact_bytes"]) is not int or type(binding["rows"]) is not int:
        raise ValueError("parent receipt does not bind these exact artifact bytes/batch")
    return batch,binding


def frozen_runs():
    path=ROOT/"research/duplex_causal_headless_protocol_v1.json"
    raw=path.read_text(encoding="utf8").encode()
    if _sha(raw)!=PROTOCOL_SHA:raise ValueError("frozen protocol changed")
    p=strict_json(raw)
    return [f"{phase['phase']}-l{layout}" for phase in p["phases"] for layout in sorted(p["layouts"])]


def bounded_read(path,limit):
    with path.open("rb") as f:data=f.read(limit+1)
    if len(data)>limit:raise ValueError("oversize owned artifact")
    return data


def review_descriptor(repo,base_main,*,edge=None):
    repo=Path(repo).resolve()
    if Path(_git(repo,"rev-parse","--show-toplevel").decode().strip()).resolve()!=repo:
        raise ValueError("review must name exact repository root")
    if _git(repo,"status","--porcelain=v1","--untracked-files=all").strip():
        raise ValueError("reviewed worktree must be clean")
    head=_git(repo,"rev-parse","HEAD").decode().strip()
    base=_git(repo,"rev-parse",base_main+"^{commit}").decode().strip()
    branch=_git(repo,"branch","--show-current").decode().strip()
    ancestor=subprocess.run(["git","-C",str(repo),"merge-base","--is-ancestor",base,head],
                            capture_output=True).returncode
    if not branch.startswith("research/gpt62-05-causal-dispatch-headless-") or ancestor!=0 or base!=base_main:
        raise ValueError("review branch/main ancestry mismatch")
    paths=set(_git(repo,"diff","--name-only",base+".."+head).decode().splitlines())
    if paths!=REVIEW_PATHS:raise ValueError("review must cover all and only C1 paths")
    hashes={}
    for rel in sorted(paths):
        blob=_git(repo,"show",head+":"+rel)
        actual=(repo/rel).read_bytes().replace(b"\r\n",b"\n")
        if actual!=blob:raise ValueError("reviewed text differs from exact Git object")
        hashes[rel]=_sha(blob)
    executable=installed_edge() if edge is None else Path(edge)
    with executable.open("rb") as f:edge_sha=hashlib.file_digest(f,"sha256").hexdigest()
    return {"schema":REVIEW_SCHEMA,"commit":head,"branch":branch,"base_main":base,
            "files":hashes,"edge_sha256":edge_sha,"edge_size":executable.stat().st_size}


def verify_manifest(path,repo=ROOT):
    # The manifest is supplied by the reviewing parent, never generated and
    # silently approved by the execution entrypoint.
    manifest=strict_json(Path(path).read_bytes())
    validate_review_identity(manifest)
    actual=review_descriptor(repo,manifest["base_main"])
    if manifest!=actual:raise ValueError("reviewed code/HTML/commit/Edge identity mismatch")
    return actual


class BASIC_LIMIT(ctypes.Structure):
    _fields_=[("PerProcessUserTimeLimit",ctypes.c_longlong),("PerJobUserTimeLimit",ctypes.c_longlong),
              ("LimitFlags",W.DWORD),("MinimumWorkingSetSize",ctypes.c_size_t),
              ("MaximumWorkingSetSize",ctypes.c_size_t),("ActiveProcessLimit",W.DWORD),
              ("Affinity",ctypes.c_size_t),("PriorityClass",W.DWORD),("SchedulingClass",W.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_=[(k,ctypes.c_ulonglong) for k in
              ("ReadOperationCount","WriteOperationCount","OtherOperationCount",
               "ReadTransferCount","WriteTransferCount","OtherTransferCount")]


class EXTENDED_LIMIT(ctypes.Structure):
    _fields_=[("BasicLimitInformation",BASIC_LIMIT),("IoInfo",IO_COUNTERS),
              ("ProcessMemoryLimit",ctypes.c_size_t),("JobMemoryLimit",ctypes.c_size_t),
              ("PeakProcessMemoryUsed",ctypes.c_size_t),("PeakJobMemoryUsed",ctypes.c_size_t)]


class ACCOUNTING(ctypes.Structure):
    _fields_=[(k,ctypes.c_longlong) for k in ("TotalUserTime","TotalKernelTime","ThisPeriodTotalUserTime","ThisPeriodTotalKernelTime")]+[
              (k,W.DWORD) for k in ("TotalPageFaultCount","TotalProcesses","ActiveProcesses","TotalTerminatedProcesses")]


class STARTUPINFO(ctypes.Structure):
    _fields_=[("cb",W.DWORD),("lpReserved",W.LPWSTR),("lpDesktop",W.LPWSTR),("lpTitle",W.LPWSTR)]+[
              (k,W.DWORD) for k in ("dwX","dwY","dwXSize","dwYSize","dwXCountChars","dwYCountChars","dwFillAttribute","dwFlags")]+[
              ("wShowWindow",W.WORD),("cbReserved2",W.WORD),("lpReserved2",ctypes.c_void_p),
              ("hStdInput",W.HANDLE),("hStdOutput",W.HANDLE),("hStdError",W.HANDLE)]


class PROCESSINFO(ctypes.Structure):
    _fields_=[("hProcess",W.HANDLE),("hThread",W.HANDLE),("dwProcessId",W.DWORD),("dwThreadId",W.DWORD)]


def _api():
    if os.name!="nt":raise OSError("Windows owned Job supervision required")
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    signatures={
      "CreateJobObjectW":(W.HANDLE,[ctypes.c_void_p,W.LPCWSTR]),
      "SetInformationJobObject":(W.BOOL,[W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD]),
      "QueryInformationJobObject":(W.BOOL,[W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD,ctypes.c_void_p]),
      "CreateProcessW":(W.BOOL,[W.LPCWSTR,W.LPWSTR,ctypes.c_void_p,ctypes.c_void_p,W.BOOL,W.DWORD,
                                ctypes.c_void_p,W.LPCWSTR,ctypes.POINTER(STARTUPINFO),ctypes.POINTER(PROCESSINFO)]),
      "AssignProcessToJobObject":(W.BOOL,[W.HANDLE,W.HANDLE]),
      "ResumeThread":(W.DWORD,[W.HANDLE]),
      "WaitForSingleObject":(W.DWORD,[W.HANDLE,W.DWORD]),
      "GetExitCodeProcess":(W.BOOL,[W.HANDLE,ctypes.POINTER(W.DWORD)]),
      "TerminateProcess":(W.BOOL,[W.HANDLE,W.UINT]),
      "TerminateJobObject":(W.BOOL,[W.HANDLE,W.UINT]),
      "CloseHandle":(W.BOOL,[W.HANDLE]),
      "OpenJobObjectW":(W.HANDLE,[W.DWORD,W.BOOL,W.LPCWSTR]),
      "IsProcessInJob":(W.BOOL,[W.HANDLE,W.HANDLE,ctypes.POINTER(W.BOOL)]),
      "GetCurrentProcess":(W.HANDLE,[]),
    }
    for name,(ret,args) in signatures.items():
        f=getattr(k,name);f.restype=ret;f.argtypes=args
    return k


def _require(ok):
    if not ok:raise ctypes.WinError(ctypes.get_last_error())


def job_member(name):
    if type(name) is not str or not JOB_NAME.fullmatch(name):return False
    k=_api();handle=k.OpenJobObjectW(0x0004,False,name) # JOB_OBJECT_QUERY
    if not handle:return False
    try:
        yes=W.BOOL()
        _require(k.IsProcessInJob(k.GetCurrentProcess(),handle,ctypes.byref(yes)))
        return bool(yes.value)
    finally:k.CloseHandle(handle)


def _active(k,job):
    data=ACCOUNTING()
    _require(k.QueryInformationJobObject(job,1,ctypes.byref(data),ctypes.sizeof(data),None))
    return data.ActiveProcesses


def supervise(build_command,cwd,*,deadline_seconds=360.,cleanup_reserve=5.):
    """Hard owned-job cap with absolute execution cutoff and bounded cleanup.

    Only the fresh suspended child and its Job descendants may be terminated.
    A cleanup failure or forced cleanup can never be reported as success.
    """
    if not 0<cleanup_reserve<deadline_seconds<=360.:raise ValueError("invalid hard deadline")
    started=time.monotonic();deadline=started+deadline_seconds;cutoff=deadline-cleanup_reserve
    k=_api();name=JOB_PREFIX+uuid.uuid4().hex
    job=k.CreateJobObjectW(None,name)
    _require(job)
    pi=PROCESSINFO();assigned=False;resumed=False
    try:
        if ctypes.get_last_error()==183:raise RuntimeError("unexpected Job name collision")
        limits=EXTENDED_LIMIT()
        limits.BasicLimitInformation.LimitFlags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; no breakaway
        _require(k.SetInformationJobObject(job,9,ctypes.byref(limits),ctypes.sizeof(limits)))
        command=list(map(str,build_command(name)))
        si=STARTUPINFO();si.cb=ctypes.sizeof(si)
        cmd=ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
        # CREATE_SUSPENDED|CREATE_NO_WINDOW, no inheritable handles.
        _require(k.CreateProcessW(command[0],cmd,None,None,False,0x4|0x08000000,None,
                                  str(cwd),ctypes.byref(si),ctypes.byref(pi)))
        _require(k.AssignProcessToJobObject(job,pi.hProcess));assigned=True
        if time.monotonic()>=cutoff:raise TimeoutError("deadline before owned child start")
        previous=k.ResumeThread(pi.hThread)
        _require(previous!=0xffffffff);resumed=True
        wait=k.WaitForSingleObject(pi.hProcess,max(0,int((cutoff-time.monotonic())*1000)))
        forced=False;reason="child_exit"
        if wait==0x102:forced=True;reason="absolute_execution_cutoff"
        elif wait!=0:forced=True;reason="unknown_child_wait"
        exit_code=None
        if wait==0:
            code=W.DWORD();_require(k.GetExitCodeProcess(pi.hProcess,ctypes.byref(code)));exit_code=code.value
            # A nonzero exit, or remaining descendants, cannot certify normal
            # completion. Briefly allow driver-owned normal teardown.
            clean_until=min(cutoff,time.monotonic()+2.)
            while _active(k,job)>0 and time.monotonic()<clean_until:time.sleep(.02)
            if _active(k,job)>0:forced=True;reason="owned_descendants_remained"
        active_before_cleanup=_active(k,job)
        if forced:
            _require(k.TerminateJobObject(job,0xC1))
            while _active(k,job)>0 and time.monotonic()<deadline:time.sleep(.02)
            remaining_ms=max(0,int((deadline-time.monotonic())*1000))
            if k.WaitForSingleObject(pi.hProcess,remaining_ms)==0:
                code=W.DWORD();_require(k.GetExitCodeProcess(pi.hProcess,ctypes.byref(code)));exit_code=code.value
        remaining=_active(k,job)
        return {"status":"clean_exit" if not forced and exit_code==0 and remaining==0 else "failed_closed",
                "reason":reason,"child_exit_code":exit_code,"forced_cleanup":forced,
                "owned_processes_before_cleanup":active_before_cleanup,
                "owned_processes_remaining":remaining,"owned_job_empty":remaining==0,
                "deadline_seconds":deadline_seconds,"cleanup_reserve_seconds":cleanup_reserve}
    finally:
        # On assignment failure terminate only the exact newly-created
        # suspended child. Otherwise closing this unique Job kills only its
        # owned members, including on exceptions or supervisor interruption.
        if pi.hProcess and not assigned:
            k.TerminateProcess(pi.hProcess,0xC1)
            k.WaitForSingleObject(pi.hProcess,1000)
        if pi.hThread:k.CloseHandle(pi.hThread)
        if pi.hProcess:k.CloseHandle(pi.hProcess)
        k.CloseHandle(job)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe-base-main")
    parser.add_argument("--run-reviewed-isolated-headless",action="store_true")
    parser.add_argument("--review-manifest",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run_reviewed_isolated_headless:
        if not args.describe_base_main:parser.error("only read-only review description without explicit launch")
        print(json.dumps(review_descriptor(ROOT,args.describe_base_main),sort_keys=True));return
    if args.describe_base_main:parser.error("description and actual launch are mutually exclusive")
    if args.review_manifest is None or args.output is None:parser.error("independent review manifest and new output required")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":raise ValueError("CUDA disabled before supervisor")
    reviewed=verify_manifest(args.review_manifest)
    output=args.output.resolve();manifest=args.review_manifest.resolve()
    if output.is_relative_to(ROOT) or manifest.is_relative_to(ROOT):
        raise ValueError("review manifest and output must remain outside clean Git tree")
    if not output.parent.is_dir():raise ValueError("existing owned output directory required")
    receipt=output.with_name(output.name+".supervisor.json")
    partial=output.with_name(output.name+".partial.jsonl")
    if any(x.exists() for x in (output,receipt,partial)):raise FileExistsError("preserve previous attempt")
    # Fresh independent nonce ties this particular parent-owned Job run,
    # not merely a reviewed source tree, to the child's final artifact.
    nonce=uuid.uuid4().hex
    def command(job):
        return [sys.executable,"-B","-m","openskydive.duplex.causal_headless_controls",
                "--run-isolated-headless","--reviewed-protocol-sha",PROTOCOL_SHA,
                "--review-manifest",str(manifest),"--owned-job-name",job,"--run-nonce",nonce,"--output",str(output)]
    result=supervise(command,ROOT)
    if result["status"]=="clean_exit":
        try:
            # Read only after the exact child exited and its Job was empty.
            result=bind_clean_exit(result,bounded_read(output,MAX_GZIP),bounded_read(partial,MAX_JSON),
                                   reviewed,nonce,frozen_runs())
        except Exception:
            result.update(status="failed_closed",reason="final_artifact_binding_failed")
    with receipt.open("x",encoding="utf8") as f:
        json.dump(result,f,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(result,sort_keys=True))
    if result["status"]!="clean_exit":raise SystemExit(1)


if __name__=="__main__":main()
