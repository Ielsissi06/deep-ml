import numpy as np

# ---- provided (the simulated device: do not change)
class SimGPU:
    """A simulated GPU with one stream. All times are microseconds on one shared clock."""

    def __init__(self, scripts, launch_us):
        self._scripts = {name: list(durations) for name, durations in scripts.items()}
        self._calls = {name: 0 for name in scripts}
        self._launch_us = launch_us
        self._host = 0.0
        self._stream_end = 0.0

    def now(self):
        """Read the host clock."""
        return self._host

    def launch(self, name):
        """Queue the next call of kernel `name` on the stream and return at once."""
        k = self._calls[name]
        duration = self._scripts[name][k]
        self._calls[name] = k + 1
        start = max(self._host, self._stream_end)
        self._stream_end = start + duration
        self._host += self._launch_us

    def synchronize(self):
        """Block the host until every queued kernel has finished."""
        self._host = max(self._host, self._stream_end)
# ---- end provided


def time_kernel(dev, name, warmup, iters):
    """Return `iters` per-call times of kernel `name` after `warmup` untimed calls."""
    for i in range(warmup):
        dev.launch(name)
    
    itertime = []
    for i in range(iters):
        dev.synchronize()
        start = dev.now()
        dev.launch(name)
        dev.synchronize()
        end = dev.now()
        itertime.append(end - start)
    
    return itertime



def compare_kernels(dev, baseline, candidate, warmup, iters):
    """Benchmark two kernels and decide whether the candidate is measurably faster."""
    base = time_kernel(dev, baseline, warmup, iters)
    cand = time_kernel(dev, candidate, warmup, iters)

    result = {}
    for key, kernel in {'baseline':base, 'candidate':cand}.items():
        dict = {}
        dict['median'] = round(np.median(kernel), 4)
        dict['q1'] = round(np.percentile(kernel, 25), 4)
        dict['q3'] = round(np.percentile(kernel, 75), 4)
        result[key] = dict
    
    result['speedup'] = round(result['baseline']['median'] / result['candidate']['median'], 4)
    
    if (result['baseline']['q1'] > result['candidate']['q3']): 
        result['verdict'] = 'faster'
    elif (result['baseline']['q3'] < result['candidate']['q1']): 
        result['verdict'] = 'slower'
    else:
        result['verdict'] = 'no measurable change'
    
    return result



    
