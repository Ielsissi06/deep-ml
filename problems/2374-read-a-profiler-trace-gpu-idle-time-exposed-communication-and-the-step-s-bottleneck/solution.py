def analyze_trace(events, top_k, tiny_us):
    """Summarise each training step of a profiler trace and name its bottleneck."""
    steps = {}
    for dict in events:
        if dict["kind"] != "step": continue
        steps[dict["name"]] = {}
        steps[dict["name"]]['step'] = dict["name"]
        steps[dict["name"]]['start'] = dict["start"]
        steps[dict["name"]]['end'] = dict["end"]
        steps[dict["name"]]['within'] = []

    for dict in events:
        if dict["kind"] == "step": continue
        for step in steps.values():
            if dict["start"] >= step["start"] and dict["end"] <= step["end"]:
                step['within'].append(dict)

    result = []
    for step_name, contents in sorted(steps.items(), key=lambda x: x[1]['start']):
        contents['within'].sort(key=lambda event: event['start'])

        ret = {}
        ret['step'] = step_name
        ret['wall'] = contents['end'] - contents['start']

        kernel_times = {}
        total_kernel_time = 0.0
        prev_kernel_end = 0.0
        wait_time = 0.0
        occupied_time = 0.0
        prev_end = 0.0
        tiny_kernels = 0
        total_kernels = 0
        for lane in contents['within']:
            if lane['kind'] in ('kernel', 'collective'):
                    occupied_time += max(0.0, lane['end'] - max(lane['start'], prev_end))
                    prev_end = max(prev_end, lane['end'])

            if lane['kind'] == 'kernel':
                total_kernels += 1
                if lane['end'] - lane['start'] < tiny_us:
                    tiny_kernels += 1

                if lane['name'] not in kernel_times:
                    kernel_times[lane['name']] = 0
                kernel_times[lane['name']] += lane['end'] - lane['start']

                if lane['start'] > prev_kernel_end: 
                    total_kernel_time += lane['end'] - lane['start']
                elif lane['end'] < prev_kernel_end: continue
                else:
                    total_kernel_time += lane['end'] - prev_kernel_end
                prev_kernel_end = lane['end']
            
            if lane['kind'] == 'dataloader_wait':
                wait_time += lane['end'] - lane['start']

        ret['gpu_busy'] = total_kernel_time
        ret['gpu_idle'] = ret['wall'] - total_kernel_time
        ret['idle_share'] = ret['gpu_idle'] / ret['wall']

        sorted_kernels = sorted(kernel_times.items(), key=lambda x: (-x[1], x[0]))
        ret['top_kernels'] = [list(x) for x in sorted_kernels[:top_k]]

        ret['data_wait'] = wait_time
        ret['exposed_comm'] = occupied_time - total_kernel_time
        ret['tiny_kernels'] = tiny_kernels

        if ret['data_wait'] >= 0.25 * ret['wall']:
            ret['verdict'] = "input_bound"
        elif ret['exposed_comm'] >= 0.15 * ret['wall']:
            ret['verdict'] = "communication_bound"
        elif ret['idle_share'] >= 0.3 and 2*tiny_kernels >= total_kernels and total_kernels > 0:
            ret['verdict'] = "launch_bound"
        elif ret['idle_share'] >= 0.3:
            ret['verdict'] = "host_bound"
        else: ret['verdict'] = "compute_bound"

        result.append(ret)
    
    return result