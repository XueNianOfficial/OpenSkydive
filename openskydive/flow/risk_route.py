"""Choose once per resume whether the frozen policy needs additional evidence."""

from .renewal import Frame, RateProbe, disappearance_risk

THRESHOLD = 0.20
PROBES = ("prior", "fixed", "actual")
MODES = ("direct", "age", *PROBES)
PRIOR = RateProbe().distribution()


def propose(data, times, sources, actions, lag=8000, budget=30000):
    """Read a causal prefix. Delay only the arms selected on the first proposal.

    A delayed arm follows the age rule until a command or a proposal. A new
    command cancels pending confirmation but leaves the scene estimator intact.
    All arms share the same GRU output and the same observed visibility bits.
    """
    items = {name: [] for name in MODES}
    decisions = []
    for episode, clock in enumerate(times.tolist()):
        fixed, actual = RateProbe(fixed_gap=True), RateProbe()
        start = waiting = None
        previous = 0
        for j, now in enumerate(clock):
            if now < 0:
                break
            obs = data[episode, j]
            if obs[8:].any():
                start = now if obs[11] else None
                waiting, previous = None, 0
            drawn = int(sources[episode, j])
            if drawn < 0:
                continue
            bits = tuple(obs[:4].tolist())
            if any(v not in (0, 1) for v in bits):
                raise ValueError("nonbinary predicted bits")
            frame = Frame(drawn, now, tuple(map(int, bits)))
            accepted = actual.observe(frame)
            if fixed.observe(frame) != accepted:
                raise ValueError("inconsistent acceptance")
            if start is None or drawn < start or not accepted:
                continue
            code = actions[episode, j]
            if code not in range(5):
                raise ValueError("invalid action")
            action = int(code)
            if not action or not obs[action - 1]:
                previous = 0
                continue
            proposal = [episode, start, now, drawn, action]
            age = now + lag - drawn
            if waiting is None:
                waiting = []
                if age > budget:
                    probs = {
                        "prior": disappearance_risk(age, PRIOR),
                        "fixed": fixed.disappearance(action - 1, now, lag),
                        "actual": actual.disappearance(action - 1, now, lag),
                    }
                    waiting = ["age"] + [k for k in PROBES if probs[k] >= THRESHOLD]
                    decisions.append((proposal, probs))
                for name in MODES:
                    if name not in waiting:
                        items[name].append(proposal)
            elif age <= budget or previous == action:
                for name in waiting:
                    items[name].append(proposal)
                waiting = []
            previous = action
            if not waiting:
                start = None
    return items, decisions
