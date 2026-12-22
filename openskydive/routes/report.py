"""Produce a compact, machine-readable report and verify trace consistency."""
import json
import statistics
from pathlib import Path


def summarize(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    stats = read('results.json')
    live = read('live.json')
    races = read('trace.json')
    def verify(trace):
        version = 0
        node = trace[0]['node']
        steps = 0
        for item in trace:
            assert item['version'] >= version
            version = item['version']
            if item['event'] == 'commit':
                assert item['source'] == node
                node = item['node']
                steps += 1
            if item['event'] in ('drop_state', 'drop_move'):
                assert item['old_version'] < version
            assert node == item['node'] and steps == item['frame']
        assert node == trace[-1]['goal']
        return steps
    for row in live['runs'] + races:
        assert verify(row['trace']) == row['steps']
    timing = {}
    for key in ('invalidated_ms', 'stopped_ms', 'decoded_ms', 'first_new_commit_ms',
                'overlapping_rounds'):
        values = [r[key] - (r['arrival_ms'] if key.endswith('_ms') else 0) for r in live['runs']]
        timing[key] = [round(x, 3) for x in (min(values), statistics.median(values), max(values))]
    stats['live'] = dict(trials=len(live['runs']), frames=live['frames'],
                         stale_committed=sum(r['stale_committed'] for r in live['runs']),
                         min_median_max=timing)
    stats['example'] = [r for r in live['runs'][0]['trace']
                        if r['event'] not in ('think', 'pointer_down')]
    return stats


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    stats = summarize(root / 'artifacts/routes')
    print(json.dumps(stats['live'], indent=2))
    (root / 'research/route_results.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
