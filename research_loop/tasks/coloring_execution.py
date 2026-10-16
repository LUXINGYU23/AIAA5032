"""Run each submitted method in a fresh sandbox; score only outside that sandbox."""
from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / 'tasks/coloring'


def runtime_identity(config):
    backend = config.get('execution', 'docker')
    if backend == 'docker':
        image = config.get('evaluator_image', 'research-coloring-evaluator:local')
        info = json.loads(subprocess.check_output(['docker','image','inspect',image], text=True))[0]
        return {'backend': backend, 'image_id':info['Id'], 'architecture':info['Architecture']}
    if backend != 'macos' or sys.platform != 'darwin':
        raise ValueError('coloring execution requires Docker or explicit macOS Seatbelt; no shell fallback')
    import numpy
    return {'backend':backend, 'numpy':numpy.__version__, 'python':sys.version, 'machine':platform.machine(),
            'platform':platform.platform(), 'limitation':'Development only: macOS denies subprocess creation and cannot enforce Linux two-core/12 GiB cgroups; use Docker for parallel benchmark methods.'}


def _read_colors(path):
    # Candidate-controlled output may be a symlink, FIFO or oversized file.
    import stat
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
            return []
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return []
        value = json.loads(raw)
        return value.get('colors', []) if isinstance(value,dict) else []
    finally:
        os.close(fd)


def execute_method(files, data, workdir, runtime, seconds):
    workdir.mkdir(parents=True,exist_ok=True)
    root = workdir.resolve() / ('execution-'+uuid.uuid4().hex)
    method = root/'method'
    method.mkdir(parents=True)
    for name, source in files.items():
        destination = method/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(source)
    child = root/'child.py'
    child.write_bytes((PACKAGE/'evaluator/child.py').read_bytes())
    colorings, receipts = [], []
    for i, graph in enumerate(data["instances"]):
        directory = root/f'graph-{i}'
        output = directory/'output'
        output.mkdir(parents=True)
        request = directory/'input.json'
        request.write_text(json.dumps({**data,'instances':[graph]}))
        result_path = output/'decision.json'
        name = 'research-coloring-'+uuid.uuid4().hex
        env = {'PATH':'/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONHASHSEED':'0',
               'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','HOME':str(output),'TMPDIR':str(output)}
        if runtime['backend'] == 'docker':
            command = ['docker','run','--name',name,'--rm','--network','none','--read-only',
                       '--cap-drop','ALL','--security-opt','no-new-privileges','--pids-limit','64',
                       '--cpus','2','--memory','12g','--memory-swap','12g',
                       '--ulimit','fsize=1048576:1048576', '--user',f'{os.getuid()}:{os.getgid()}',
                       '--tmpfs','/tmp:rw,nosuid,nodev,size=64m',
                       '-v',f'{method}:/method:ro','-v',f'{child}:/child.py:ro',
                       '-v',f'{request}:/input.json:ro','-v',f'{output}:/output:rw',
                       '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0',
                       '-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1',
                       '--entrypoint','python',runtime['image_id'],'-I','/child.py','/method','/input.json','/output/decision.json']
            process_env = None  # Docker client needs its transport configuration; no host env is passed to the container.
        else:
            read_roots = ['/System','/usr','/bin','/sbin','/Library','/dev','/private/etc',
                          str(Path(sys.base_prefix).resolve()), str(Path(sys.prefix).resolve()), str(method),str(child),str(request),str(output)]
            profile = ('(version 1)(deny default)(allow process-exec sysctl-read mach-lookup)(allow signal (target same-sandbox))'
                       '(allow file-read-metadata)(allow file-read* (literal "/"))'
                       '(allow file-read* '+ ' '.join('(subpath '+json.dumps(p)+')' for p in read_roots)+')'
                       '(allow file-write* (subpath '+json.dumps(str(output))+') (literal "/dev/null"))')
            command = ['/usr/bin/sandbox-exec','-p',profile,sys.executable,'-I',str(child),str(method),str(request),str(result_path)]
            process_env = env
        started = time.monotonic()
        # The parent never imports submitted code, and kills descendants even after a successful exit.
        process = subprocess.Popen(command, env=process_env, cwd=output, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        timeout = False
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timeout = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if runtime['backend'] == 'docker':
                subprocess.run(['docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
        if runtime['backend'] == 'docker' and not timeout and process.returncode in (125,126,127):
            raise RuntimeError('Docker evaluator failed to launch; this is not a method score')
        colors = []
        if not timeout and process.returncode == 0:
            try:
                colors = _read_colors(result_path)
            except (OSError,ValueError,RecursionError):
                pass
        colorings.append(colors)
        receipts.append({'graph_index':i,'seconds':time.monotonic()-started,'timed_out':timeout,'exit_code':process.returncode})
    return colorings, receipts
