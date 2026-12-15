#!/usr/bin/env python3
"""CPU-only DSpark 1214 sidecar. Requires NumPy and Linux GCC (OpenMP)."""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from functools import lru_cache

sys.dont_write_bytecode = True
import numpy as np
import pack_deepseek41_basalt as b

# Evaluate all the reference scale candidates using precomputed float32 errors.
# Preserve NumPy's pairwise sum over 16 elements, including tie order.
KERNEL = r'''
#include <stdint.h>
void run(int n, const uint8_t *src, uint8_t *out, const uint8_t *base,
         const uint8_t *codes, const float *err, const int *steps, int count){
#pragma omp parallel for num_threads(12) schedule(static)
 for(int i=0;i<n;i++){
  uint8_t *dst=out+36*i;
  for(int j=0;j<4;j++){
   const uint8_t *p=src+17*(2*i+j/2);
   int e=*p++, m=0, x[16];
   for(int k=0;k<16;k++){
    x[k]=(p[k]>>(4*(j%2)))&15;
    if((x[k]&7)>m)m=x[k]&7;
   }
   int start=base[e*8+m],best=start;
   float minerr=__builtin_inff();
   for(int d=0;d<count;d++){
    int c=start+steps[d];
    if(c<0 || c>126)continue;
    const float *a=err+(e*127+c)*8;
    float s[8];
    for(int k=0;k<8;k++)s[k]=a[x[k]&7]+a[x[k+8]&7];
    float v=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    if(v<minerr){best=c;minerr=v;if(v==0)break;}
   }
   dst[j]=best;
   const uint8_t *q=codes+(e*127+best)*16;
   for(int k=0;k<8;k++)dst[4+8*j+k]=q[x[k]]|(q[x[k+8]]<<4);
  }
 }
}
'''


def kernel():
    fd = os.memfd_create('dspark_cpu')
    try:
        path = f'/proc/self/fd/{fd}'
        subprocess.run(['gcc', '-x', 'c', '-', '-O3', '-march=native', '-fopenmp',
                        '-shared', '-fPIC', '-ffp-contract=off', '-o', path],
                       input=KERNEL.encode(), pass_fds=(fd,), check=True)
        fn = ctypes.CDLL(path).run
        fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*6 + [ctypes.c_int]
        fn.restype = None
        return fn
    finally:
        os.close(fd)


@lru_cache(16)
def tables(gs, lo, hi):
    exp = np.clip(np.arange(256, dtype=np.int32), lo, hi)
    x = np.ldexp(b.MXFP4_VALUES[None, None, :], exp[:, None, None]-127)
    base = b.ue4m3_round(x[:, 0, :8] / (np.float32(6)*gs))
    sd = b.UE4M3[:127, None]*gs
    inv = np.divide(np.float32(1), sd, out=np.zeros_like(sd), where=sd > 0)
    codes = b.e2m1_round(x*inv)
    err = np.ascontiguousarray(((b.E2M1[codes]*sd-x)**2)[:, :, :8])
    return base, codes, err, np.array(sorted(b.FP4Q_STEPS, key=abs), np.int32)


def convert(raw, rows, cols):
    src = np.frombuffer(raw, np.uint8).reshape(-1, 17)
    ex = src[:, 0]
    lo, hi = int(ex.min()), int(ex.max())
    if hi > 180 or src.size != rows*cols//32*17:
        raise ValueError('invalid MXFP4 matrix')
    # Max of both half-blocks, grouped by shared exponent.
    q = src[:, 1:]
    mx = np.maximum((q & 7).max(1), (q >> 4 & 7).max(1))
    gs = b.fp4q_global(np.ldexp(b.MXFP4_VALUES[mx], ex.astype(np.int32)-127).max())
    lut = tables(gs, lo, hi)
    out = np.empty((rows*cols//64, 36), np.uint8)
    run(len(out), src.ctypes.data, out.ctypes.data, *(a.ctypes.data for a in lut), len(lut[-1]))
    return out.tobytes(), float(gs)


def check(ok):
    if not ok:
        raise ValueError('DSpark sidecar validation failed')


def verify(path, entries, g, dense, experts):
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        check(b.HEADER.unpack_from(m)[:4] == (b'BASALTMF', 2, 6, len(m)))
        offsets = {}
        for i, entry in enumerate(entries):
            name, off, size, digest, _ = b.ENTRY.unpack_from(m, 64+128*i)
            key = name.rstrip(b'\0').decode()
            check((key, off, size, digest) == entry and off+size <= len(m))
            check(hashlib.sha256(memoryview(m)[off:off+size]).digest() == digest)
            offsets[key] = off
            print(key, off, size, digest.hex())
        check(dense['bytes'] == 599949312 and dense['count'] == 25)
        for t in dense['tensors']:
            n = t['rows']*t['cols']
            at = offsets['dspark/dense']+t['offset']+n
            check(np.isfinite(np.frombuffer(m, '<f2', n//32, at)).all())
        check(experts['nvfp4_expert_bytes'] == 96*19906576)
        for i in range(96):
            at = offsets['dspark/experts']+i*19906576
            scales = np.frombuffer(m, 'u1', 19906560, at).reshape(-1, 36)[:, :4]
            check(scales.max() <= 126)
            del scales
            tail = struct.unpack_from('<4f', m, at+19906560)
            check(np.isfinite(tail).all() and min(tail[:3]) > 0 and tail[3] == 0)
        at = offsets['dspark/gguf']
        check(struct.unpack_from('<4sIQ', m, at) == (b'GGUF', 3, 44))
        keep = [t for t in g.tensors if t.name in experts['kept_tensors']]
        check(len(keep) == 44 and sum(t.type_name == 'F32' for t in keep) == 42)
        pos = b.align_up(24+len(g.metadata_raw)+sum(24+len(t.name.encode())+8*len(t.shape) for t in keep), g.alignment)
        for t in keep:
            pos = b.align_up(pos, g.alignment)
            n = t.expected_bytes()
            if t.type_name == 'BF16':
                check(((np.frombuffer(m, '<u2', n//2, at+pos) & 0x7f80) != 0x7f80).all())
            else:
                check(np.isfinite(np.frombuffer(m, '<f4', n//4, at+pos)).all())
            pos += n
        check(pos == experts['dspark_gguf_bytes'])
        print('verified bytes:', len(m), 'nonfinite: 0')


def main(src, dst):
    global run
    start = time.monotonic()
    g = b.check_dspark(src)
    run = kernel()
    test = np.random.default_rng(41).integers(0, 256, (4096, 17), dtype=np.uint8)
    test[:, 0] = 110 + test[:, 0] % 17
    check(convert(test, 128, 1024) == b.nvfp4_matrix(b.dequant_mxfp4(test, 128, 1024)))
    with src.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    print('source', sha)
    w = b.ModelWriter(dst, exclusive=True)
    try:
        dense = b.write_dspark_dense(g, w)
        print('dense', time.monotonic()-start)
        tensors = {t.name: t for t in g.tensors}
        ids = [sorted(row) for row in b.DSPARK_SEED]
        def chunks():
            for stage, row in enumerate(ids):
                for expert in row:
                    scales = []
                    for role in b.ROLES:
                        t = tensors[f'blk.{stage}.ffn_{role}_exps.weight']
                        cols, rows, count = t.shape
                        check(t.type_name == 'MXFP4' and count == 128)
                        size = t.expected_bytes()//count
                        raw = b.pread_exact(src, g.data_start+t.offset+expert*size, size)
                        data, gs = convert(raw, rows, cols)
                        yield data
                        scales.append(gs)
                    yield struct.pack('<4f', *scales, 0.)
                print('stage', stage, time.monotonic()-start)
        # Use the stock layout/selection/GGUF writer, replacing only its slow generator.
        class FastWriter:
            add_bytes = w.add_bytes
            def add_chunks(self, name, original):
                return w.add_chunks(name, chunks() if name == 'dspark/experts' else original)
        experts = b.write_dspark_nvfp4(g, FastWriter(), keep=32)
        check(experts['kept_experts'] == ids)
        meta = dict(format='basalt', arch='dspark32_sidecar', version=2, source_sha256=sha,
                    kept_experts=ids, dense=dense, experts=experts,
                    sha256={k: h.hex() for k, _, _, h in w.entries})
        w.add_bytes('meta', json.dumps(meta, sort_keys=True).encode())
        w.close()
        verify(dst, w.entries, g, dense, experts)
        print('total seconds', time.monotonic()-start)
    except BaseException:
        w.f.close()
        dst.unlink(missing_ok=True)
        raise


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
