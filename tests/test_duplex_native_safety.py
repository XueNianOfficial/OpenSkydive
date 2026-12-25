"""Native safety regressions: all Windows input/capture calls mocked, no OS actions."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.duplex import ActionCommand
from openskydive.duplex import native_guard as ng
from openskydive.duplex import win32_driver as wd
from openskydive.duplex.desktop_env import RealDesktopEnv


class FakeGuard:
    bounds = (100, 100, 200, 200)

    def __init__(self):
        self.fg = 10
        self.fault = None
        self.bad_x = None
        self.bad_focus = False

    def trip(self, reason):
        self.fault = reason

    def require_live_session(self):
        if self.fault:
            raise ng.SafetyViolationError(self.fault)

    def foreground(self, expected=None):
        self.require_live_session()
        if self.fg != 10 or expected not in (None, 10):
            self.trip("foreign fg")
            raise ng.SafetyViolationError("foreign fg")
        return 10

    def point(self, sx, sy, expected=None):
        self.require_live_session()
        if sx == self.bad_x or expected not in (None, 10):
            self.trip("foreign hit")
            raise ng.SafetyViolationError("foreign hit")
        return 10

    def keyboard(self, expected):
        self.foreground(expected)
        if self.bad_focus:
            self.trip("foreign child")
            raise ng.SafetyViolationError("foreign child")

    def scene(self):
        self.foreground()
        return ()


@pytest.fixture
def motor(monkeypatch):
    d = wd.Win32Driver(rect=(100, 100, 100, 100))
    g = FakeGuard()
    d.bind_guard(g)
    cursor = [120, 120]
    sent = []
    hook = [None]
    held = [False]

    def send(items):
        assert len(items) == 1
        item = items[0]
        if item.type == wd.INPUT_MOUSE:
            flags = item.u.mi.dwFlags
            if flags & wd.MOUSEEVENTF_MOVE:
                cursor[:] = [item.u.mi.dx, item.u.mi.dy]
            sent.append(("mouse", flags))
        else:
            sent.append(("key", item.u.ki.dwFlags, item.u.ki.wVk))
        if hook[0]:
            hook[0](item)
        return 1

    monkeypatch.setattr(wd, "_send_inputs", send)
    monkeypatch.setattr(wd, "_screen_to_absolute", lambda x, y: (x, y))
    monkeypatch.setattr(wd, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(wd, "external_held_input", lambda *_: held[0])
    yield d, g, cursor, sent, hook, held
    d.close()


def test_unbound_driver_no_input(monkeypatch):
    d = wd.Win32Driver(rect=(100, 100, 100, 100))
    monkeypatch.setattr(wd, "_send_inputs", lambda _: pytest.fail("unexpected OS input"))
    outcome = d.execute(ActionCommand(kind="click", xy=(20, 20)))
    assert outcome.safety_blocked and not outcome.dispatched
    d.close()


def test_callback_is_effect_and_events_accepted(motor):
    d, _, _, sent, _, _ = motor
    callbacks = []
    d.on_input_sent = callbacks.append
    result = d.execute(ActionCommand(kind="click", xy=(30, 30)))
    assert result.dispatched
    assert [e["type"] for e in result.details["input_events"]] == [
        "mouse_move", "mouse_down", "mouse_up"
    ]
    assert result.details["accepted_input_events"] == len(sent) == 3
    assert callbacks[0]["type"] == "mouse_down"
    assert result.details["first_input_at"] <= result.details["first_effect_input_at"]
    assert result.details["first_effect_input_at"] == callbacks[0]["at"]
    assert not d.held_state()["mouse_buttons"]


def test_stale_before_dispatch_no_input(motor):
    d, _, _, sent, _, _ = motor
    outcome = d.execute(ActionCommand(kind="click", xy=(20, 20)), valid=lambda: False)
    assert outcome.interrupted and not outcome.dispatched and not sent


def test_epoch_change_after_move_prevents_down(motor):
    d, _, _, sent, hook, _ = motor
    hook[0] = lambda _: d.cancel_active()
    outcome = d.execute(ActionCommand(kind="click", xy=(22, 22)))
    assert outcome.interrupted and not outcome.dispatched
    assert len(sent) == 1
    assert sent[0][1] & wd.MOUSEEVENTF_MOVE
    assert outcome.details["first_effect_input_at"] is None


def test_focus_switch_after_move_prevents_down(motor):
    d, g, _, sent, hook, _ = motor
    hook[0] = lambda _: setattr(g, "fg", 99)
    outcome = d.execute(ActionCommand(kind="click", xy=(20, 20)))
    assert outcome.safety_blocked and not outcome.dispatched
    assert len(sent) == 1 and sent[0][1] & wd.MOUSEEVENTF_MOVE
    assert g.fault


def test_cancel_after_down_cleanup_only(motor):
    d, _, _, sent, _, _ = motor
    d.on_input_sent = lambda _: d.cancel_active()
    result = d.execute(ActionCommand(kind="double_click", xy=(30, 30)))
    assert result.interrupted and not result.dispatched
    assert [e["type"] for e in result.details["input_events"]] == [
        "mouse_move", "mouse_down", "cleanup_mouse_up"
    ]
    assert result.details["accepted_input_events"] == 2
    assert result.details["partial_input"]
    assert not d.held_state()["mouse_buttons"]


def test_external_modifier_fails_without_release(motor):
    d, g, _, sent, _, held = motor
    held[0] = True
    result = d.execute(ActionCommand(kind="hotkey", keys=("ctrl", "a")))
    assert result.paused_by_user and not sent
    assert g.fault


def test_inside_arena_cursor_takeover_is_sticky(motor):
    d, g, cursor, sent, _, _ = motor
    assert d.execute(ActionCommand(kind="click", xy=(30, 30))).dispatched
    cursor[:] = [152, 155]  # still within permitted arena, but not our last cursor position
    before = len(sent)
    result = d.execute(ActionCommand(kind="click", xy=(36, 36)))
    assert result.paused_by_user and len(sent) == before
    assert g.fault
    with pytest.raises(ng.SafetyViolationError):
        d.reset_takeover()


def test_foreign_focused_child_blocks_keyboard(motor):
    d, g, _, sent, _, _ = motor
    g.bad_focus = True
    result = d.execute(ActionCommand(kind="hotkey", keys=("ctrl", "s")))
    assert result.safety_blocked and not sent


def test_drag_path_foreign_midpoint_preflight(motor):
    d, g, _, sent, _, _ = motor
    g.bad_x = 150
    result = d.execute(ActionCommand(kind="drag", xy=(20, 20), end_xy=(80, 20),
                                     meta={"steps": 6}))
    assert result.safety_blocked and not sent


def test_system_shortcut_rejected(motor):
    d, _, _, sent, _, _ = motor
    result = d.execute(ActionCommand(kind="hotkey", keys=("alt", "f4")))
    assert result.safety_blocked and not sent


@pytest.fixture
def native(monkeypatch):
    fg = [11]
    top = [11, 10]
    children = {10: [101], 11: [111]}
    owners = {10: (7, 8), 11: (7, 8), 101: (7, 8), 111: (7, 8), 99: (9, 9)}
    roots = {10: 10, 11: 11, 101: 10, 111: 11, 99: 99}
    rects = {10: (100, 100, 200, 200), 11: (110, 110, 130, 130),
             99: (115, 115, 125, 125)}
    focused = [111]
    captured = []

    def ident(hwnd):
        return ng.WindowIdentity(hwnd, *owners[hwnd]) if hwnd in owners else None

    def print_window(hwnd, rect):
        captured.append(hwnd)
        return np.full((rect[3]-rect[1], rect[2]-rect[0], 3), hwnd, dtype=np.uint8)

    monkeypatch.setattr(ng, "user32", SimpleNamespace(
        GetForegroundWindow=lambda: fg[0], WindowFromPoint=lambda _: 111
    ))
    monkeypatch.setattr(ng, "window_identity", ident)
    monkeypatch.setattr(ng, "root_of", lambda h: roots.get(h, 0))
    monkeypatch.setattr(ng, "visible_window", lambda _: True)
    monkeypatch.setattr(ng, "top_level_windows", lambda: list(top))
    monkeypatch.setattr(ng, "window_rect", lambda h: rects[h])
    monkeypatch.setattr(ng, "child_windows", lambda h: children[h])
    monkeypatch.setattr(ng, "focused_window", lambda _: focused[0])
    monkeypatch.setattr(ng, "print_owned_surface", print_window)
    guard = ng.OwnedDesktopGuard([10, 11], 10, 7, (100, 100, 100, 100), lambda: True)
    return guard, fg, top, children, owners, roots, focused, captured


def test_owned_surfaces_only_composition(native):
    guard, _, _, _, _, _, _, captured = native
    image = guard.capture()
    assert captured == [10, 11]
    assert tuple(image.shape) == (100, 100, 3)
    assert int(image[0, 0, 0]) == 10 and int(image[12, 12, 0]) == 11


def test_foreign_overlay_aborts_before_pixels_and_latches(native):
    guard, _, top, _, _, _, _, captured = native
    top.insert(0, 99)
    with pytest.raises(ng.SafetyViolationError):
        guard.capture()
    assert not captured
    top.remove(99)
    with pytest.raises(ng.SafetyViolationError):
        guard.capture()


def test_foreign_descendant_aborts_before_foreign_parent_pixels(native):
    guard, _, _, children, _, roots, _, captured = native
    children[11].append(99)
    roots[99] = 11
    with pytest.raises(ng.SafetyViolationError):
        guard.capture()
    assert 11 not in captured and 99 not in captured


def test_keyboard_focus_identity_exact(native):
    guard, _, _, _, owners, roots, focused, _ = native
    guard.keyboard(11)
    owners[199] = (9, 9)
    roots[199] = 11
    focused[0] = 199
    with pytest.raises(ng.SafetyViolationError):
        guard.keyboard(11)


def test_unbound_capture_and_system_notepad_disabled():
    with pytest.raises(ng.SafetyViolationError):
        wd.MssArenaFeed().start()
    with pytest.raises(ng.SafetyViolationError):
        RealDesktopEnv(use_notepad=True)



def test_ready_handshake_bounded_and_valid():
    import io
    import threading
    from openskydive.duplex.desktop_env import _read_worker_ready
    assert _read_worker_ready(SimpleNamespace(stdout=io.StringIO("READY 123 456\n"))) == "READY 123 456"
    released = threading.Event()
    class Slow:
        def readline(self):
            released.wait()
            return ""
    try:
        with pytest.raises(ng.SafetyViolationError):
            _read_worker_ready(SimpleNamespace(stdout=Slow()), timeout=.005)
    finally:
        released.set()


def test_passive_capture_deadline_latches_session(monkeypatch):
    import threading
    feed = wd.MssArenaFeed(rect=(100, 100, 100, 100), continuous=False)
    guard = FakeGuard()
    feed.bind_guard(guard)
    release = threading.Event()
    monkeypatch.setattr(feed, "_capture", lambda: release.wait())
    try:
        with pytest.raises(ng.SafetyViolationError):
            feed._capture_bounded(timeout=.005)
        assert guard.fault and feed.latest is None and feed._error is not None
    finally:
        release.set()


def test_worker_pid_requires_live_creation_identity_and_direct_parent(monkeypatch):
    import os
    import sys
    import psutil
    from openskydive.duplex import desktop_env as de
    launch = de._ProcessWitness(71, 100., os.getpid())
    child = de._ProcessWitness(72, 100.1, 71)
    foreign = de._ProcessWitness(73, 99., 999)
    values = {71: launch, 72: child, 73: foreign}
    monkeypatch.setattr(de, "_process_witness", lambda pid: values[pid])
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(
        cmdline=lambda: [sys._base_executable, "-m", "openskydive.duplex.desktop_env", "--worker"],
        exe=lambda: sys._base_executable,
    ))
    assert de._attest_worker(launch, 71) == launch
    assert de._attest_worker(launch, 72) == child
    with pytest.raises(ng.SafetyViolationError):
        de._attest_worker(launch, 73)
    values[71] = de._ProcessWitness(71, 120., os.getpid())
    with pytest.raises(ng.SafetyViolationError):
        de._attest_worker(launch, 72)


def test_targeted_capture_not_foreground_but_no_foreign_occlusion(native, monkeypatch):
    _, fg, top, _, _, _, _, captured=native
    tick=[123]
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:tick[0])
    monkeypatch.setattr(ng,"external_held_input",lambda *_:False)
    guard=ng.OwnedDesktopGuard([10,11],10,7,(100,100,100,100),lambda:True,
                               targeted_only=True,input_tick=123)
    fg[0]=99
    top.append(99)  # foreign foreground behind owned backdrop, not sampled
    img=guard.capture()
    assert img.shape==(100,100,3) and captured==[10,11]
    d=wd.Win32Driver(rect=(100,100,100,100))
    with pytest.raises(ng.SafetyViolationError):
        d.bind_guard(guard)
    d.close()
    tick[0]=124
    with pytest.raises(ng.SafetyViolationError):
        guard.capture()


def test_targeted_messages_never_global_and_revalidate_epoch(monkeypatch):
    from openskydive.duplex import targeted_driver as td
    class Guard(FakeGuard):
        targeted_only=True
        _fault=None
        def targeted_child(self,*_,**__): return (101,10)
        def require_targeted_child(self,*_): self.require_live_session()
    d=td.TargetedNativeDriver(rect=(100,100,100,100))
    d.bind_guard(Guard())
    sent=[]
    monkeypatch.setattr(wd,"_send_inputs",lambda *_:pytest.fail("global injection forbidden"))
    monkeypatch.setattr(td,"_client_lparam",lambda *_:123)
    monkeypatch.setattr(td,"visible_window",lambda _:True)
    monkeypatch.setattr(td,"_send_targeted",lambda hwnd,msg,wp,lp:sent.append((hwnd,msg)))
    assert d.execute(ActionCommand(kind="click",xy=(20,20))).dispatched
    assert sent==[(101,td.WM_MOUSEMOVE),(101,td.WM_LBUTTONDOWN),(101,td.WM_LBUTTONUP)]
    sent.clear()
    d.on_input_sent=lambda _:d.cancel_active()
    outcome=d.execute(ActionCommand(kind="click",xy=(22,22)))
    assert outcome.interrupted and not outcome.dispatched
    assert sent==[(101,td.WM_MOUSEMOVE),(101,td.WM_LBUTTONDOWN)]
    d.close()


def test_manual_focus_waits_foreign_transient_and_user_input(monkeypatch):
    from openskydive.duplex import desktop_env as de
    class Guard:
        identities={10:object()}
        owner_pid=7
        alive=lambda self:True
        probes=0
        confirmations=0
        def probe_manual_focus(self,hwnd,pointer):
            assert hwnd==10
            self.probes+=1
            return self.probes>1
        def confirm_manual_input_tick(self,tick):
            assert tick==2
            self.confirmations+=1
            return True
    g=Guard()
    tick=[1]
    fg=[(99,9)]
    count=[0]
    # Deterministic fake time: foreign -> transient owned -> foreign -> stable
    # owned, and a new manual tick is needed before any confirmation.
    clock=[0.]
    monkeypatch.setattr(de.time,"perf_counter",lambda:clock[0])
    def step(delay):
        clock[0]+=delay
        count[0]+=1
        if count[0]==1: fg[0]=(10,7)  # auto focus, no new user tick
        elif count[0]==2: tick[0]=2  # deliberate click, transient
        elif count[0]==3: fg[0]=(99,9)
        elif count[0]>=4: fg[0]=(10,7)
    monkeypatch.setattr(de.time,"sleep",step)
    monkeypatch.setattr(de,"foreground_window_pid",lambda:fg[0])
    monkeypatch.setattr(de,"session_last_input_tick",lambda:tick[0])
    monkeypatch.setattr(de,"get_cursor_pos",lambda:(120,120))
    monkeypatch.setattr(de,"external_held_input",lambda:False)
    monkeypatch.setattr(de,"session_input_idle_ms",lambda:1000)
    de._wait_for_manual_owned_focus(g,1.,input_tick=1)
    assert g.probes>=2 and g.confirmations==1


def test_manual_focus_foreign_until_timeout(monkeypatch):
    from openskydive.duplex import desktop_env as de
    sentinel=SimpleNamespace(identities={10:object()},owner_pid=7,alive=lambda:True)
    monkeypatch.setattr(de,"foreground_window_pid",lambda:(99,9))
    monkeypatch.setattr(de,"get_cursor_pos",lambda:(120,120))
    monkeypatch.setattr(de,"session_last_input_tick",lambda:2)
    with pytest.raises(ng.SafetyViolationError):
        de._wait_for_manual_owned_focus(sentinel,.01,input_tick=1)


def test_manual_probe_foreign_or_hidden_is_nonlatching(native,monkeypatch):
    guard,fg,top,_,_,_,_,captured=native
    fg[0]=99
    assert not guard.probe_manual_focus(11,(112,112))
    assert guard._fault is None and not captured
    fg[0]=11
    top.insert(0,99)
    assert not guard.probe_manual_focus(11,(112,112))
    assert guard._fault is None
    top.remove(99)
    assert guard.probe_manual_focus(11,(112,112))
    assert guard._fault is None
    fg[0]=99
    with pytest.raises(ng.SafetyViolationError):
        guard.scene()
    assert guard._fault


def test_manual_confirmation_external_tick_before_first_send_trips(native,monkeypatch):
    guard,_,_,_,_,_,_,_=native
    tick=[20]
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:tick[0])
    monkeypatch.setattr(ng,"external_held_input",lambda *_:False)
    assert guard.confirm_manual_input_tick(20)
    tick[0]=21
    with pytest.raises(ng.SafetyViolationError):
        guard.require_live_session()
    assert guard._fault


def test_manual_auto_foreground_without_fresh_tick_cannot_arm(monkeypatch):
    from openskydive.duplex import desktop_env as de
    guard=SimpleNamespace(identities={10:object()},owner_pid=7,alive=lambda:True,
                          probe_manual_focus=lambda *_:pytest.fail("auto focus cannot probe as manual"),
                          confirm_manual_input_tick=lambda *_:pytest.fail("auto focus cannot arm"))
    monkeypatch.setattr(de,"foreground_window_pid",lambda:(10,7))
    monkeypatch.setattr(de,"get_cursor_pos",lambda:(120,120))
    monkeypatch.setattr(de,"session_last_input_tick",lambda:20)
    with pytest.raises(ng.SafetyViolationError):
        de._wait_for_manual_owned_focus(guard,.01,input_tick=20)


def test_post_confirmation_foreground_loss_latches(native,monkeypatch):
    guard,fg,_,_,_,_,_,_=native
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:21)
    monkeypatch.setattr(ng,"external_held_input",lambda *_:False)
    assert guard.confirm_manual_input_tick(21)
    fg[0]=99
    with pytest.raises(ng.SafetyViolationError):
        guard.scene()
    assert guard._fault


def test_cancel_unissued_first_physical_event_retains_tick_guard(native,monkeypatch):
    guard,_,_,_,_,_,_,_=native
    tick=[21]
    monkeypatch.setattr(ng,"session_last_input_tick",lambda:tick[0])
    monkeypatch.setattr(ng,"external_held_input",lambda *_:False)
    assert guard.confirm_manual_input_tick(21)
    first=guard.begin_physical_input()
    assert first
    guard.cancel_unissued_physical_begin(first)
    tick[0]=22
    with pytest.raises(ng.SafetyViolationError):
        guard.require_live_session()
