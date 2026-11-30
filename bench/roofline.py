#!/usr/bin/env python
"""This Mac's measured roofs for Brazen's kernels: device-memory bandwidth (streaming copy),
FP32 FMA throughput, the cost of one dispatch (each followed by a buffer barrier, as in
every Brazen program) and of a threadgroup barrier in a 32-thread threadgroup.
Writes JSON (default bench/results/roofline.json)."""
import argparse
import json
import platform
import struct
import subprocess
from pathlib import Path

import numpy as np

from brazen import _metal as rm

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct P { uint n; uint iters; };
kernel void copy4(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],
                  constant P &p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
    if (t < p.n) b[t] = a[t];
}
kernel void fma8(device float *out [[buffer(1)]], constant P &p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
    float x0 = t * 1e-9f, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
    for (uint i = 0; i < p.iters; ++i) {
        x0 = fma(x0, 0.9999f, 1e-7f); x1 = fma(x1, 0.9999f, 1e-7f); x2 = fma(x2, 0.9999f, 1e-7f); x3 = fma(x3, 0.9999f, 1e-7f);
        x4 = fma(x4, 0.9999f, 1e-7f); x5 = fma(x5, 0.9999f, 1e-7f); x6 = fma(x6, 0.9999f, 1e-7f); x7 = fma(x7, 0.9999f, 1e-7f);
    }
    out[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}
kernel void empty(constant P &p [[buffer(30)]], uint t [[thread_position_in_grid]]) {}
kernel void barriers(device float *out [[buffer(1)]], constant P &p [[buffer(30)]], uint t [[thread_position_in_grid]],
                     uint l [[thread_index_in_threadgroup]]) {
    threadgroup float s[32];
    float x = float(l);
    for (uint i = 0; i < p.iters; ++i) {
        s[l] = x; threadgroup_barrier(mem_flags::mem_threadgroup); x += s[(l + 1) & 31];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[t] = x;
}
"""


def median_ms(ctx, prog, reps):
    rm.run(ctx, [prog])
    return float(np.median([rm.run(ctx, [prog]) for _ in range(reps)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path(__file__).parent / 'results' / 'roofline.json')
    ap.add_argument('--reps', type=int, default=9)
    a = ap.parse_args()
    n4 = 1 << 26                       # 64 Mi float4 = 1 GiB per buffer
    ctx = rm.create(SOURCE, [16 * n4, 16 * n4])
    k = lambda n, it: struct.pack('2I', n, it)  # noqa: E731
    out = {}
    ms = median_ms(ctx, rm.program(ctx, [('copy4', ((n4 + 255) // 256, 1, 1), (256, 1, 1), k(n4, 0))]), a.reps)
    out['bandwidth_GBps'] = 2 * 16 * n4 / (ms * 1e-3) / 1e9
    threads, iters = 1 << 22, 4096
    ms = median_ms(ctx, rm.program(ctx, [('fma8', (threads // 256, 1, 1), (256, 1, 1), k(threads, iters))]), a.reps)
    out['fp32_fma_TFLOPs'] = 2 * 8 * threads * iters / (ms * 1e-3) / 1e12
    n_disp = 1000
    ms = median_ms(ctx, rm.program(ctx, [('empty', (1, 1, 1), (32, 1, 1), k(0, 0))] * n_disp), a.reps)
    out['dispatch_plus_barrier_us'] = ms * 1e3 / n_disp
    env = 16384
    ms = median_ms(ctx, rm.program(ctx, [('empty', (env, 1, 1), (32, 1, 1), k(0, 0))] * 100), a.reps)
    out['dispatch_16384_simdgroups_us'] = ms * 1e3 / 100
    iters = 1000
    ms = median_ms(ctx, rm.program(ctx, [('barriers', (env, 1, 1), (32, 1, 1), k(0, iters))]), a.reps)
    out['tg_barrier_round_ns_16384_simdgroups'] = ms * 1e6 / (2 * iters)
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()  # noqa: E731
    out['machine'] = dict(chip=sh('sysctl', '-n', 'machdep.cpu.brand_string'), macos=platform.mac_ver()[0],
                          load=list(__import__('os').getloadavg()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
