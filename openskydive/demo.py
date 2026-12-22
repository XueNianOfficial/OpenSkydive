"""Local, live Qwen encoding of a synthetic desktop and CPU policy inference."""
import json
from time import perf_counter
import torch
from safetensors.torch import load_file
from .encode import Encoder, OUT, SPEC
from .policy import DualPolicy, POINT, WAIT, CANCEL
from .runtime import Session
from .scene import CENTERS, LAYOUTS, TEST_LAYOUTS, render


def main():
    torch.set_num_threads(2)
    encoder = Encoder()
    model = DualPolicy(width=SPEC['prototype']['state_dim'])
    model.load_state_dict(load_file(OUT / 'policy.safetensors'))
    events = [('指向红色', 0), (None, 0), ('改到蓝色', 1), (None, 1),
              ('等一下', WAIT + 3), ('取消任务', CANCEL + 3)]
    trace = []
    with Session(model) as session:
        for t, (command, goal) in enumerate(events):
            layout = TEST_LAYOUTS[t % len(TEST_LAYOUTS)]
            start = perf_counter()
            if command:
                session.instruct(encoder.text([command]).cpu())
            image = render(layout, session.pointer)
            screen = encoder.images([image])[0].cpu()
            proposal = session.propose(screen)
            accepted = session.commit(proposal)
            elapsed = (perf_counter() - start) * 1000
            predicted = (LAYOUTS[layout][session.pointer] if proposal.action == POINT
                         else proposal.action + 3)
            record = dict(frame=t, instruction=command, elapsed_ms=round(elapsed, 2),
                          action=SPEC['prototype']['action_space'][proposal.action],
                          xy=CENTERS[session.pointer] if proposal.action == POINT else None,
                          correct=accepted and predicted == goal)
            trace.append(record)
            print(ascii(record))
    (OUT / 'demo.json').write_text(json.dumps(trace, ensure_ascii=False, indent=2),
                                   encoding='utf-8')
    if not all(row['correct'] for row in trace):
        raise RuntimeError('Incorrect simulation result. Inspect artifacts/demo.json.')


if __name__ == '__main__':
    main()
