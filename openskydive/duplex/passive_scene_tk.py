"""Optional single-toplevel Tk passive native renderer (distinct from multiwindow runtime).

Importing this module is headless. Only the explicitly armed CLI may open a
window. No global input, foreground forcing, desktop capture or app automation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Any
import uuid

from . import APP_CODES, APP_TO_TARGET, ARENA_H, ARENA_W, ARENA_X, ARENA_Y, OUT, ROOT, TARGET_INDEX
from .passive_scene_runner import (
    FULL_H, WITNESS_H, WITNESS_CELL_W, WITNESS_ZERO, WITNESS_ONE,
    CollectionResult, LayoutPending, PassiveController, SceneOracle, SceneSpec,
    TargetBox, manifest_scenes,
)
from .passive_scene_capture import capture_worker, prepare_output, write_result

THEMES = (
    {"bg":"#e7eff9","bar":"#1b304e","dock":"#d5e2f2","card":"#ffffff","border":"#9cb3ce","ink":"#182d46","accent":"#2463cc"},
    {"bg":"#e1eee9","bar":"#1b4339","dock":"#c4ddd5","card":"#f8fffc","border":"#91b7ad","ink":"#224339","accent":"#0d927b"},
    {"bg":"#efe8f7","bar":"#35284d","dock":"#dfd1ef","card":"#fdfaff","border":"#b6a1ca","ink":"#392a4e","accent":"#7950c3"},
)
APP_LABELS = {"none":"Workspace", "notepad":"Text editor", "notes":"Notes", "calc":"Calculator",
              "settings":"Settings", "files":"Files", "calendar":"Calendar", "mail":"Mail", "terminal":"Terminal"}
HEADER_H = 52


class TkSceneRenderer:
    """All owned widgets are created/mutated only on the GUI thread."""
    def __init__(self, root: Any, tk: Any, tkfont: Any) -> None:
        self.root, self.tk, self.tkfont = root, tk, tkfont
        self.marker = tk.Canvas(root, width=ARENA_W, height=WITNESS_H, highlightthickness=0, bd=0)
        self.header = tk.Canvas(root, width=ARENA_W, height=HEADER_H, highlightthickness=0, bd=0)
        self.dock = tk.Canvas(root, highlightthickness=0, bd=0)
        self.workspace = tk.Canvas(root, highlightthickness=0, bd=0)
        self.marker.place(x=0,y=0,width=ARENA_W,height=WITNESS_H)
        self.header.place(x=0,y=WITNESS_H,width=ARENA_W,height=HEADER_H)
        self.targets: dict[str, tuple[Any,int]] = {}
        self.expected_layout: dict[Any, tuple[int,int,int,int]] = {}
        self.fonts: dict[int, Any] = {}
        self.spec: SceneSpec | None = None
        self.palette = THEMES[0]

    def _font(self, size: int):
        if size not in self.fonts:
            assert self.spec is not None
            f = self.tkfont.Font(root=self.root, family=self.spec.font_family, size=size)
            if str(f.actual("family")).casefold() != self.spec.font_family.casefold():
                raise ValueError(f"Requested font unavailable: {self.spec.font_family}")
            self.fonts[size] = f
        return self.fonts[size]

    def _text(self, c, x, y, text, size=13, *, anchor="center", fill=None):
        c.create_text(x,y,text=text,font=self._font(size),anchor=anchor,fill=fill or self.palette["ink"])

    def _target(self, canvas, name, box, label="", *, oval=False, fill=None, label_size=13):
        if name in self.targets:
            raise ValueError("Duplicate rendered target")
        draw = canvas.create_oval if oval else canvas.create_rectangle
        item = draw(*box, fill=fill or self.palette["card"], outline=self.palette["border"], width=2)
        self.targets[name] = (canvas, item)
        if label:
            x0,y0,x1,y1=box
            self._text(canvas,(x0+x1)/2,(y0+y1)/2,label,label_size)

    def _slider(self, canvas, w, y):
        x0, x1 = 100, w-100
        x = x0 + self.spec.slider_value/100*(x1-x0)
        self._text(canvas,24,y-40,"Level",13,anchor="w")
        canvas.create_line(x0,y,x1,y,fill=self.palette["border"],width=6)
        self._target(canvas,"slider_start",(x0-8,y-8,x0+8,y+8),oval=True,fill=self.palette["card"])
        self._target(canvas,"slider_end",(x1-8,y-8,x1+8,y+8),oval=True,fill=self.palette["card"])
        self._target(canvas,"slider_knob",(x-12,y-12,x+12,y+12),oval=True,fill=self.palette["accent"])
        self._text(canvas,w-24,y-40,str(self.spec.slider_value)+"%",12,anchor="e")

    def apply(self, spec: SceneSpec) -> None:
        self.spec, self.palette = spec, THEMES[spec.theme]
        self.fonts = {}
        self.targets.clear()
        self.marker.delete("all")
        self.marker.configure(bg="#000000")  # invalid until verified witness render
        for c, color in ((self.header,"bar"),(self.dock,"dock"),(self.workspace,"bg")):
            c.delete("all"); c.configure(bg=self.palette[color])
        dock_w = 250 if spec.layout_family.endswith("wide") else 210
        if spec.layout_family.startswith("left"):
            dock_x, work_x = 0, dock_w
        elif spec.layout_family.startswith("right"):
            dock_x, work_x = ARENA_W-dock_w, 0
        else:
            raise ValueError("Unknown passive layout family")
        h, w = ARENA_H-HEADER_H, ARENA_W-dock_w
        y = WITNESS_H+HEADER_H
        self.dock.place(x=dock_x,y=y,width=dock_w,height=h)
        self.workspace.place(x=work_x,y=y,width=w,height=h)
        self.expected_layout = {self.marker:(0,0,ARENA_W,WITNESS_H), self.header:(0,WITNESS_H,ARENA_W,HEADER_H),
                                self.dock:(dock_x,y,dock_w,h), self.workspace:(work_x,y,w,h)}
        self._text(self.header,22,HEADER_H/2,"OpenSkydive  /  Passive test workbench",16,anchor="w",fill="#ffffff")
        self._text(self.header,ARENA_W-22,HEADER_H/2,spec.state.upper(),13,anchor="e",fill="#ffffff")
        self._text(self.dock,18,28,"Launcher",15,anchor="w")
        for i, app in enumerate(APP_CODES[4*spec.page:4*spec.page+4]):
            y0 = 64+i*91
            self._target(self.dock,APP_TO_TARGET[app],(18,y0,dock_w-18,y0+72),APP_LABELS[app],
                         fill=self.palette["card"],label_size=13)
        self._target(self.dock,"page_flip",(18,h-76,dock_w-18,h-22),f"Page {spec.page+1}/2  >")
        c = self.workspace
        self._text(c,24,34,APP_LABELS[spec.app],19,anchor="w")
        if spec.state == "modal":
            c.create_rectangle(60,106,w-60,390,fill=self.palette["card"],outline=self.palette["border"],width=2)
            self._text(c,w/2,160,"Test confirmation",17)
            self._text(c,w/2,205,"This is an owned passive scene. No action is bound.",12)
            self._target(c,"modal_dismiss",(88,266,w/2-10,336),"Cancel")
            self._target(c,"modal_confirm",(w/2+10,266,w-88,336),"Confirm")
            return
        if spec.app == "none":
            self._text(c,w/2,h/2,"Open a test workspace from the launcher",17)
        elif spec.app == "calc":
            c.create_rectangle(28,70,w-28,126,fill=self.palette["card"],outline=self.palette["border"])
            self._text(c,w-44,98,str((spec.seed*7)%1009),22,anchor="e")
            sy, rh, gap = 148, 57, 9
            col_w = (w-56-3*gap)/4
            entries = (("7","8","9","*"),("4","5","6","-"),("1","2","3","+"),("C","0","=",None))
            symbol = {"*":"mul","-":"minus","+":"plus","=":"eq","C":"clear"}
            for row, vals in enumerate(entries):
                for col, label in enumerate(vals):
                    if label is None: continue
                    x0=28+col*(col_w+gap); y0=sy+row*(rh+gap)
                    self._target(c,"calc_"+symbol.get(label,label),(x0,y0,x0+col_w,y0+rh),label,label_size=18)
            self._slider(c,w,480)
        elif spec.app in ("notes","notepad"):
            name = "notes_input" if spec.app == "notes" else "notepad_editor"
            self._target(c,name,(28,82,w-28,356),"")
            self._text(c,46,110,f"Owned test note {spec.seed % 997}",14,anchor="w")
            self._text(c,46,150,"A static sample for passive visual localization.",12,anchor="w")
            if spec.app == "notes":
                self._target(c,"notes_save",(28,384,w/2-10,454),"Save")
                self._target(c,"notes_clear",(w/2+10,384,w-28,454),"Clear")
        elif spec.app == "settings":
            for i,(name,label,value) in enumerate(zip(("toggle_sync","toggle_notify","toggle_turbo"),("Sync","Notifications","Turbo"),spec.toggles)):
                y0=86+i*91
                c.create_rectangle(28,y0,w-28,y0+73,fill=self.palette["card"],outline=self.palette["border"])
                self._text(c,45,y0+36,label,14,anchor="w")
                self._target(c,name,(w-152,y0+12,w-45,y0+61),"ON" if value else "OFF")
            self._slider(c,w,450)
        else:
            for i in range(5):
                y0=88+i*75
                c.create_rectangle(28,y0,w-28,y0+58,fill=self.palette["card"],outline=self.palette["border"])
                self._text(c,44,y0+29,f"{APP_LABELS[spec.app]} sample {i+1}",13,anchor="w")

    def oracle(self,spec: SceneSpec) -> SceneOracle:
        if self.spec != spec:
            raise ValueError("Renderer scene changed")
        if (self.root.winfo_width(), self.root.winfo_height()) != (ARENA_W,FULL_H):
            raise LayoutPending("Root client geometry pending")
        for c,(x,y,w,h) in self.expected_layout.items():
            if not c.winfo_ismapped() or (c.winfo_x(),c.winfo_y(),c.winfo_width(),c.winfo_height()) != (x,y,w,h):
                raise LayoutPending("Child canvas geometry pending")
        actual = []
        for name,(canvas,item) in self.targets.items():
            x0,y0,x1,y1 = (float(q) for q in canvas.coords(item))
            ox,oy = canvas.winfo_x(),canvas.winfo_y()-WITNESS_H
            cw,ch = canvas.winfo_width(),canvas.winfo_height()
            if not (0<=x0<x1<=cw and 0<=y0<y1<=ch):
                raise ValueError("Target not inside its actual child canvas")
            actual.append(TargetBox(name,(x0+ox,y0+oy,x1+ox,y1+oy)))
        return SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,
                           tuple(sorted(actual,key=lambda b:TARGET_INDEX[b.name])))

    def witness(self, bits: tuple[int, ...]) -> None:
        if len(bits)*WITNESS_CELL_W != ARENA_W:
            raise ValueError("Witness width")
        self.marker.delete("all")
        for i,bit in enumerate(bits):
            color = "#%02x%02x%02x" % (WITNESS_ONE if bit else WITNESS_ZERO)
            self.marker.create_rectangle(i*WITNESS_CELL_W,0,(i+1)*WITNESS_CELL_W,WITNESS_H,
                                         fill=color,outline="",width=0)


def run_native(output: Path, specs: tuple[SceneSpec,...], *, max_seconds: float,
               hard_exit_on_stall: bool = False) -> dict:
    """Dedicated optional native invocation. Call only after reviewed authorization."""
    if os.name != "nt" or not 5 <= max_seconds <= 120:
        raise ValueError("Native Windows collection requires a bounded 5–120s run")
    if output.resolve().parent != OUT.resolve():
        raise ValueError("Output must be a new direct child of the project's ignored artifacts/duplex directory")
    from .native_guard import (OwnedDesktopGuard, SafetyViolationError, external_held_input,
                               root_of, session_input_idle_ms, session_last_input_tick,
                               window_identity, window_rect)
    from .win32_driver import enable_dpi_awareness
    input_tick = session_last_input_tick()
    if (session_input_idle_ms() < 5000 or external_held_input()
            or session_last_input_tick() != input_tick):
        raise SafetyViolationError("Passive collector requires at least 5 seconds of untouched input")
    run_id = uuid.uuid4().hex
    ready_queue: queue.Queue = queue.Queue(maxsize=1)
    ack_queue: queue.Queue = queue.Queue(maxsize=1)
    stop, worker_failed, watchdog_done, abort_requested = [threading.Event() for _ in range(4)]
    controller: PassiveController | None = None
    root = worker = None
    result: CollectionResult | None = None
    started = time.perf_counter()
    heartbeat = [started]
    watchdog_reason = [""]
    def input_changed() -> bool:
        return session_last_input_tick() != input_tick or external_held_input()
    def passive_live() -> bool:
        return (not abort_requested.is_set() and not worker_failed.is_set() and not stop.is_set()
                and time.perf_counter()-started < max_seconds and not input_changed())
    def mark() -> None:
        heartbeat[0] = time.perf_counter()
    def watchdog() -> None:
        # Independent of the Tk event loop (never calls Tk). If a native API
        # stalls the owner itself, only the explicitly dedicated CLI process
        # may terminate itself. Its planned directory remains incomplete.
        while not watchdog_done.wait(.1):
            now=time.perf_counter()
            try:
                external = not stop.is_set() and input_changed()
            except Exception:
                external = True
            reason = ("Passive input-session changed/unavailable" if external else
                      "Overall passive run deadline" if now-started >= max_seconds else
                      "GUI heartbeat deadline" if now-heartbeat[0] >= 8 else "")
            if reason:
                watchdog_reason[0]=reason;abort_requested.set()
                if watchdog_done.wait(2): return
                if hard_exit_on_stall:
                    os._exit(70)  # only this dedicated process; never kill a foreign PID
                return
    def trace_events() -> None:
        # Bounded by MAX_SCENES through the controller; no GUI thread disk IO.
        i=0
        try:
            with (output/"event_trace.jsonl").open("x",encoding="utf-8") as f:
                while True:
                    current=controller
                    if current is not None:
                        events=tuple(current.events[i:])
                        for e in events: f.write(json.dumps(asdict(e),ensure_ascii=False)+"\n")
                        if events: f.flush();i+=len(events)
                    if watchdog_done.wait(.05):
                        current=controller
                        if current is not None:
                            for e in tuple(current.events[i:]): f.write(json.dumps(asdict(e),ensure_ascii=False)+"\n")
                            f.flush()
                        return
        except OSError:
            worker_failed.set()
    watchdog_thread=threading.Thread(target=watchdog,name="passive-watchdog",daemon=True)
    trace_thread=threading.Thread(target=trace_events,name="passive-trace",daemon=True)
    watchdog_thread.start()
    trace_started=False
    try:
        # Dedicated watchdog covers initial mkdir/manifest fsync as well as
        # every GUI turn, capture, owned cleanup and final manifest fsync.
        prepare_output(output,run_id,specs)
        mark();trace_thread.start();trace_started=True
    except BaseException:
        watchdog_done.set();watchdog_thread.join(timeout=.3)
        raise
    try:
        enable_dpi_awareness()
        import tkinter as tk
        import tkinter.font as tkfont
        if not passive_live():
            raise SafetyViolationError("External input before owned window creation")
        root=tk.Tk();root.withdraw()
        root.title("OpenSkydive owned passive test window")
        root.overrideredirect(True)
        root.geometry(f"{ARENA_W}x{FULL_H}+{ARENA_X}+{ARENA_Y-WITNESS_H}")
        root.resizable(False,False)
        renderer=TkSceneRenderer(root,tk,tkfont)
        def finish(value: CollectionResult) -> None:
            nonlocal result
            if not value.complete:
                detail = watchdog_reason[0] or ("Capture/trace queue failure" if worker_failed.is_set() else
                         "Overall passive run deadline" if time.perf_counter()-started >= max_seconds else "")
                if detail:
                    value=CollectionResult(False,f"{value.reason}; {detail}",value.accepted,value.events)
            result=value;stop.set();mark();root.quit()
        def abort(reason: str) -> None:
            if controller is not None:
                controller.abort(reason)
            elif result is None:
                finish(CollectionResult(False,reason,(),()))
        def schedule(delay: int, callback) -> object:
            def turn():
                mark();callback();mark()
            return root.after(delay,turn)
        def take_ack():
            try:return ack_queue.get_nowait()
            except queue.Empty:return None
        def bootstrap():
            nonlocal controller,worker
            mark()
            try:
                if not passive_live():raise SafetyViolationError("External input before first READY")
                # Win32 identity is this process's *only* exact visible root.
                hwnd=root_of(int(root.winfo_id()));ident=window_identity(hwnd)
                expected=(ARENA_X,ARENA_Y-WITNESS_H,ARENA_X+ARENA_W,ARENA_Y+ARENA_H)
                if ident is None or ident.pid != os.getpid() or window_rect(hwnd) != expected:
                    raise SafetyViolationError("Exact owned root or physical geometry mismatch")
                guard=OwnedDesktopGuard([hwnd],hwnd,os.getpid(),
                    (expected[0],expected[1],ARENA_W,FULL_H),lambda:not stop.is_set(),
                    targeted_only=True,input_tick=input_tick)
                # No PrintWindow, I/O, or waits in GUI callbacks. Writer checks
                # exact root/descendants/occlusion and input tick pre/post.
                def live_writer():
                    if not passive_live():raise SafetyViolationError("Passive input/session changed")
                    guard.require_live_session()
                worker=threading.Thread(target=capture_worker,name="passive-native-writer",daemon=True,
                    args=(ready_queue,ack_queue,output,run_id,guard.capture,live_writer,stop,worker_failed))
                controller=PassiveController(specs,schedule,time.perf_counter,renderer,ready_queue.put_nowait,
                    take_ack,passive_live,finish,settle_ms=50,poll_ms=10,render_timeout_s=3,capture_timeout_s=3)
                worker.start();controller.start()
            except Exception as exc:
                abort(f"{type(exc).__name__}: {exc}")
            mark()
        root.protocol("WM_DELETE_WINDOW",lambda:abort("Owned window closed"))
        root.bind("<Escape>",lambda _e:abort("Operator stopped passive window"))
        if not passive_live():raise SafetyViolationError("External input before showing owned window")
        root.deiconify()  # ordinary owned-window visibility, no forced foreground/topmost
        schedule(120,bootstrap)
        root.mainloop()
        if result is None:
            result=CollectionResult(False,"Owned GUI exited without protocol terminal state",(),())
    except Exception as exc:
        if result is None:result=CollectionResult(False,f"{type(exc).__name__}: {exc}",(),())
    finally:
        stop.set();mark()
        if root is not None:
            try:root.destroy()
            except Exception:pass
        if worker is not None:worker.join(timeout=.3)
        mark()
    try:
        assert result is not None
        return write_result(output,run_id,specs,result,bool(worker and worker.is_alive()))
    finally:
        watchdog_done.set()
        if trace_started:trace_thread.join(timeout=.3)
        watchdog_thread.join(timeout=.3)


def wait_owned_child(process, timeout_s: float) -> tuple[int, bool]:
    """Outer hard limit on our exact Popen process handle, never a PID search."""
    try:
        return process.wait(timeout=timeout_s), False
    except subprocess.TimeoutExpired:
        process.terminate()
        try:return process.wait(timeout=1), True
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait(timeout=1), True


def run_supervised_native(output: Path, train_count: int, val_count: int, max_seconds: float) -> tuple[int, bool]:
    """Start direct base Python (not the Windows venv redirect launcher).

    The parent retains the actual child's OS process handle. No stdout/stderr
    pipes can block the child: both streams go to a new dedicated log file.
    Child also has an independent self-watchdog through final manifest fsync.
    """
    if os.name != "nt" or not 5 <= max_seconds <= 120:
        raise ValueError("Native supervisor requires a bounded Windows run")
    manifest_scenes(train_count,val_count)
    if output.resolve().parent != OUT.resolve() or output.exists():
        raise ValueError("Supervisor output must be a fresh direct artifact directory")
    base=Path(sys._base_executable).resolve()
    if not base.is_file() or base.name.lower() != "python.exe":
        raise RuntimeError("Direct base interpreter unavailable; no wrapper fallback")
    token=uuid.uuid4().hex
    child_env=dict(os.environ)
    child_env.update({"PYTHONPATH": os.pathsep.join((str(ROOT),sysconfig.get_path("purelib"))),
                      "PYTHONNOUSERSITE":"1", "PYTHONDONTWRITEBYTECODE":"1", "CUDA_VISIBLE_DEVICES":"-1",
                      "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENSKYDIVE_PASSIVE_TOKEN":token})
    args=[str(base),"-m","openskydive.duplex.passive_scene_tk","--execute-native",
          "--output",str(output.resolve()),"--train-count",str(train_count),"--val-count",str(val_count),
          "--max-seconds",str(max_seconds),"--worker-parent",str(os.getpid()),"--worker-token",token]
    log_path=output.with_name(output.name+".supervisor.log")
    with log_path.open("xb") as log:
        process=subprocess.Popen(args,cwd=ROOT,env=child_env,stdin=subprocess.DEVNULL,stdout=log,
                                 stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        return wait_owned_child(process,max_seconds+3)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-count",type=int,default=2)
    p.add_argument("--val-count",type=int,default=2)
    p.add_argument("--max-seconds",type=float,default=15)
    p.add_argument("--execute-native",action="store_true",help="Explicitly arm this dedicated owned passive window")
    p.add_argument("--worker-parent",type=int,help=argparse.SUPPRESS)
    p.add_argument("--worker-token",help=argparse.SUPPRESS)
    args=p.parse_args()
    if not args.execute_native:p.error("Native launch requires explicit --execute-native authorization")
    if args.worker_parent is None and args.worker_token is None:
        rc,timed_out=run_supervised_native(args.output,args.train_count,args.val_count,args.max_seconds)
        print("PASSIVE_SINGLEWINDOW_SUPERVISOR "+json.dumps({"exit_code":rc,"outer_timeout":timed_out,
              "manifest":(args.output/"manifest.json").is_file()},ensure_ascii=False),flush=True)
        raise SystemExit(70 if timed_out else rc)
    if (args.worker_parent != os.getppid() or not args.worker_token or
        args.worker_token != os.environ.pop("OPENSKYDIVE_PASSIVE_TOKEN",None)):
        p.error("Passive worker requires its direct owning supervisor and run token")
    specs=manifest_scenes(args.train_count,args.val_count)
    outcome=run_native(args.output,specs,max_seconds=args.max_seconds,hard_exit_on_stall=True)
    print("PASSIVE_SINGLEWINDOW_RESULT "+json.dumps({k:outcome[k] for k in ("complete","accepted_count","train_frames","val_frames","abort_reason","worker_still_live_at_shutdown")},ensure_ascii=False),flush=True)
    raise SystemExit(0 if outcome["complete"] else 2)


if __name__ == "__main__":
    main()
