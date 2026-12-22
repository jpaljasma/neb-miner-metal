"""Compare prepared Metal scans against a pinned main checkout, without pool access."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import secrets
import statistics
import subprocess
import tempfile
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'build' / 'kepler-screen'
SRC = Path('node/crates/neb-gpuminer/src')
TEST = 'metal_scanner::metal_pairs::screen_replay::compare_main'
KEPLER = (3737, 4014, 4015, 4394, 4762, 5315, 5690, 6209)
TESS = (742, 837)
ARMS = ('main', 'candidate')
DESKTOP = {'WindowServer', 'Terminal', 'ControlCenter', 'NotificationCent', 'NotificationCenter'}


def gpu_clients():
    data = subprocess.check_output(['ioreg', '-ar', '-c', 'AGXDeviceUserClient'])
    clients = {}
    for client in plistlib.loads(data):
        owner = client.get('IOUserClientCreator', '')
        for queue in client.get('AppUsage', []):
            clients[owner] = max(clients.get(owner, 0), queue['lastSubmittedTime'])
    if not clients:
        raise SystemExit('Cannot verify Metal activity')
    return clients


def check_idle():
    names = subprocess.check_output(['ps', '-axo', 'comm='], text=True).splitlines()
    for name in names:
        exe = Path(name.strip()).name.lower()
        if exe in {'neb-miner-metal', 'metal_factorial', 'combined_pairs'} or exe.startswith('neb_gpuminer-'):
            raise SystemExit(f'Close {exe} before benchmarking. No process was stopped.')


def build(root, target):
    cmd = ['cargo', 'test', '--locked', '--release', '--manifest-path', 'node/Cargo.toml',
           '--target-dir', str(target), '-p', 'neb-gpuminer', '--features', 'metal',
           '--lib', '--no-run', '--message-format=json-render-diagnostics']
    artifacts = subprocess.check_output(cmd, cwd=root, text=True)
    binary, = [Path(a['executable']) for a in map(json.loads, artifacts.splitlines())
               if a.get('executable') and a['target']['name'] == 'neb_gpuminer']
    return binary


def main_binary(revision, out):
    # Both builds use the same driver. Main only has the ordinary dedicated screen.
    with tempfile.TemporaryDirectory(dir=BUILD) as directory:
        root = Path(directory)
        with subprocess.Popen(['git', 'archive', revision], cwd=ROOT, stdout=subprocess.PIPE) as archive:
            subprocess.run(['tar', '-xf', '-', '-C', root], stdin=archive.stdout, check=True)
            if archive.wait():
                raise SystemExit('Could not export main')
        driver = SRC / 'kepler_screen_replay.rs'
        (root / driver).write_bytes((ROOT / driver).read_bytes())
        with (root / SRC / 'metal_pairs.rs').open('a') as module:
            module.write('''
#[cfg(test)]
#[path = "kepler_screen_replay.rs"]
mod screen_replay;
#[cfg(test)]
fn check_replay_screen(scan: &PairScan, _: usize) {
    assert!(scan.can_triple && scan.first.is_some());
}
''')
        # Native build scripts embed the absolute source path; expire their cache with the archive.
        binary = build(root, root / 'target')
        return binary.rename(out / binary.name)


def receive(worker, prefix):
    for line in worker.stdout:
        if line.startswith(prefix):
            return line.strip()[len(prefix):]
    raise RuntimeError(f'Worker {worker.pid} exited before {prefix}; inspect its log')


def send(worker, message):
    print(message, file=worker.stdin, flush=True)


def stop(worker):
    if worker.poll() is None:
        worker.terminate()
        worker.wait()


def replay(workers, stream, rounds, other):
    writer = csv.writer(stream)
    writer.writerow(('tess', 'live', 'block', 'arm', 'screened', 'completed', 'fingerprint', 'wall_ns'))
    own = {f'pid {w.pid}' for w in workers.values()}
    for tess in TESS:
        for live in KEPLER:
            for worker in workers.values():
                if (tess, live) != (TESS[0], KEPLER[0]):
                    send(worker, 'next')
                if receive(worker, 'ready,') != f'{tess},{live}':
                    raise ValueError('Worker fixture mismatch')
            print(f'Kepler {live}, TESS {tess}', flush=True)
            before = gpu_clients()
            for block in range(rounds + 1):
                pair = []
                for arm in (ARMS if block % 2 else reversed(ARMS)):
                    worker = workers[arm]
                    send(worker, block)
                    prefix = f'visit,{tess},{live},{block},'
                    screened, completed, fingerprint, ns = receive(worker, prefix).split(',')
                    pair.append((screened, completed, fingerprint))
                    writer.writerow((tess, live, block, arm, screened, completed, fingerprint, ns))
                stream.flush()
                if pair[0] != pair[1]:
                    raise ValueError(f'Ordered result mismatch at {tess}/{live}/{block}')
                if block % 8 == 0 or block == rounds:
                    for owner, stamp in gpu_clients().items():
                        pid, _, name = owner.partition(', ')
                        if stamp > before.get(owner, 0) and pid not in own and name not in DESKTOP:
                            other.add(owner)
    for worker in workers.values():
        send(worker, 'next')
        tail = worker.stdout.read()
        if worker.wait() or 'test result: ok. 1 passed' not in tail:
            raise RuntimeError(f'Worker {worker.pid} failed: {tail}')


def score(rows, contended):
    for tess in TESS:
        for live in KEPLER:
            ratios = []
            rates = {arm: [] for arm in ARMS}
            for block in range(65):
                pair = {}
                for arm in (ARMS if block % 2 else reversed(ARMS)):
                    r = next(rows, None)
                    if not r or (int(r['tess']), int(r['live']), int(r['block']), r['arm']) != (tess, live, block, arm):
                        raise ValueError('Incomplete or non-alternating replay')
                    pair[arm] = r
                if any(pair['main'][k] != pair['candidate'][k] for k in ('screened', 'completed', 'fingerprint')):
                    raise ValueError('Mismatched paired results')
                if block:
                    for arm, row in pair.items():
                        rates[arm].append(1000 * int(row['completed']) / int(row['wall_ns']))
                    ratios.append(math.log(int(pair['main']['wall_ns']) / int(pair['candidate']['wall_ns'])))
            mean = statistics.mean(ratios)
            half = 1.669402 * statistics.stdev(ratios) / 8  # 90% Student t, 63 df
            low, high = math.expm1(mean - half), math.expm1(mean + half)
            label = 'PROVISIONAL' if contended else 'PASS' if low > 0.0015 else 'BELOW GATE'
            old, new = (statistics.geometric_mean(rates[arm]) for arm in ARMS)
            yield (f'Kepler {live}, TESS {tess}: {old:.3f} -> {new:.3f} MH/s; {math.expm1(mean):+.3%} '
                   f'(90% CI {low:+.3%} to {high:+.3%}) {label}')
    if next(rows, None) is not None:
        raise ValueError('Unexpected extra visits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='main', help='Main revision to pin before building')
    parser.add_argument('--smoke', action='store_true', help='Check both orders without scoring')
    args = parser.parse_args()
    check_idle()
    revision = subprocess.check_output(['git', 'rev-parse', '--verify', '--end-of-options', args.base + '^{commit}'],
                                       cwd=ROOT, text=True).strip()
    seed = secrets.token_hex(16)
    out = BUILD / seed
    out.mkdir(parents=True)
    print(f'Main: {revision}\nResults: {out}', flush=True)
    binaries = {'main': main_binary(revision, out), 'candidate': build(ROOT, BUILD / 'candidate-target')}
    env = dict(os.environ, NEB_SCREEN_SEED=seed, NEB_COMBINED_PAIRS='1')
    env['NEB_MAINNET_DATASET'] = str(Path(env.get('NEB_MAINNET_DATASET', ROOT / 'build/neb-datasets.bin')).resolve())
    check_idle()
    workers = {}
    other = set()
    with ExitStack() as stack:
        for arm, binary in binaries.items():
            log = stack.enter_context((out / f'{arm}.log').open('x'))
            worker = subprocess.Popen([binary, '--exact', TEST, '--ignored', '--nocapture', '--test-threads=1'],
                                      cwd=ROOT, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            stack.callback(stop, worker)
            workers[arm] = worker
            print(f'{arm} PID {worker.pid}', flush=True)
        metadata = {'base': revision, 'seed': seed, 'smoke': args.smoke,
                    'pids': {a: w.pid for a, w in workers.items()},
                    'sha256': {a: hashlib.sha256(b.read_bytes()).hexdigest() for a, b in binaries.items()}}
        (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
        with (out / 'visits.csv').open('x', newline='') as stream:
            replay(workers, stream, 2 if args.smoke else 64, other)
    if other:
        (out / 'contended').write_text('\n'.join(sorted(other)) + '\n')
        print(f'Warning: other Metal activity: {sorted(other)}. Results are provisional.')
    if args.smoke:
        print('Matched smoke replay passed; no performance score.')
        return
    with (out / 'visits.csv').open() as stream:
        summary = '\n'.join(score(csv.DictReader(stream), bool(other)))
    (out / 'score.txt').write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
