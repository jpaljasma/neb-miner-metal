"""Compare warm, complete headers after observing both table builds."""
import asyncio, os, runpy, sys, struct, hashlib, json
from pathlib import Path
def digest(data):
    return hashlib.sha256(data).hexdigest()
mod=runpy.run_path('pow/bench/results/2026-12-13-kepler-batches/replay.py')
r=mod['replay']
w=r['w']
if not __debug__:
    raise SystemExit("Requires assertions")
dataset=Path(sys.argv[3]).resolve()
assert r['digest'](dataset)==w.DATASET_SHA256
async def compare(binary, jobs, completed, start):
    r['exclusive']()
    connected=asyncio.get_running_loop().create_future()
    async with await asyncio.start_server(lambda reader,writer: connected.set_result((reader,writer)),'127.0.0.1',0) as srv:
        proc=await asyncio.create_subprocess_exec(binary,'--stratum-adapter','--dataset',dataset,
            '--node',f'127.0.0.1:{srv.sockets[0].getsockname()[1]}',
            env=dict(os.environ,NEB_COMBINED_PAIRS='1',NEB_CACHE_EXPERIMENT='triples'),
            stderr=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL)
        ready=asyncio.Event()
        async def log():
            out=bytearray()
            async for line in proc.stderr:
                out.extend(line)
                if b'Metal TESS triple table ready' in line:ready.set()
            return out.decode()
        stderr=asyncio.create_task(log())
        try:
            reader,writer=await asyncio.wait_for(connected,10)
            assert await w.read_frame(reader)==(1,w.HELLO)
            for job in range(1,start+len(completed)):
                if job>=start:assert ready.is_set()
                writer.write(jobs[job-1])
                await writer.drain()
                hits=[]
                while True:
                    kind,payload=await w.read_frame(reader)
                    if kind==8:
                        assert struct.unpack('<Q',payload)==(job,)
                        break
                    assert kind==6
                    serial,nonce=w.PAIR.unpack(payload)
                    assert serial==job
                    hits.append(nonce)
                if job>=start:
                    assert hits and hits==sorted(set(hits))
                    completed[job-start]=hits
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(proc.wait(),5)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            out=await stderr
    sent,written,pressure,errors=map(int,w.SUBMISSION_FINAL.search(out).groups())
    assert sent==written and not pressure and not errors
    assert tuple(map(int,w.FINAL_ATTEMPTS.search(out).groups()))[1:]==(0,0)
    assert 'disabled:' not in out and out.count('Metal combined table ready')==2 and ready.is_set()
    return dict(sha256=r['digest'](binary),matched=[dict(job=start+i,count=len(h),digest=digest(b''.join(struct.pack('<I',n) for n in h))) for i,h in enumerate(completed)])
async def main():
    jobs=r['packets']('recent',198,True)
    a,b=[None,None],[None,None]
    async with asyncio.timeout(115):
        x=await compare(Path(sys.argv[1]).resolve(),jobs,a,4)
        y=await compare(Path(sys.argv[2]).resolve(),jobs,b,4)
    assert a==b
    print(json.dumps([x,y]))
asyncio.run(main())
