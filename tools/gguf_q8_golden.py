#!/usr/bin/env python3
"""Independent GGUF/Q8_0 reader.

Written from the ggml spec, NOT from the Rust crate: block_q8_0 is
{ ggml_half d; int8_t qs[32]; } = 34 bytes, blocks laid out consecutively
along ne[0] (the fastest-varying / input dimension).

Produces a golden vector for the Rust side to be checked against.

Needs numpy; nothing else outside the standard library.
"""
import struct, sys, json
import numpy as np

TYPES = {0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',
         8:'str',9:'arr',10:'u64',11:'i64',12:'f64'}
FMT = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
SZ  = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

class R:
    def __init__(self, b): self.b=b; self.p=0
    def take(self,n):
        v=self.b[self.p:self.p+n]; self.p+=n; return v
    def u32(self): return struct.unpack('<I', self.take(4))[0]
    def u64(self): return struct.unpack('<Q', self.take(8))[0]
    def s(self):
        n=self.u64(); return self.take(n).decode('utf-8', 'replace')
    def val(self, t):
        if t==8: return self.s()
        if t==9:
            et=self.u32(); n=self.u64()
            return [self.val(et) for _ in range(n)]
        return struct.unpack(FMT[t], self.take(SZ[t]))[0]

# ggml type -> (block elems, block bytes)
GGML = {0:('F32',1,4), 1:('F16',1,2), 2:('Q4_0',32,18), 8:('Q8_0',32,34)}

def parse(path):
    with open(path,'rb') as f:
        head = f.read(64*1024*1024)
    r=R(head)
    assert r.take(4)==b'GGUF', 'bad magic'
    ver=r.u32(); n_tensors=r.u64(); n_kv=r.u64()
    meta={}
    for _ in range(n_kv):
        k=r.s(); t=r.u32(); meta[k]=r.val(t)
    tensors={}
    for _ in range(n_tensors):
        name=r.s(); nd=r.u32()
        dims=[r.u64() for _ in range(nd)]
        ttype=r.u32(); off=r.u64()
        tensors[name]=dict(dims=dims, ttype=ttype, off=off)
    align = meta.get('general.alignment', 32)
    pos = r.p
    if pos % align: pos += align - (pos % align)
    return ver, meta, tensors, pos, align

def q8_0_dequant_row(buf, n_blocks):
    """Independent block_q8_0 decode: f16 d, then 32 int8."""
    out=np.empty(n_blocks*32, dtype=np.float64)
    for b in range(n_blocks):
        blk = buf[b*34:(b+1)*34]
        d = np.frombuffer(blk[0:2], dtype='<f2')[0]
        q = np.frombuffer(blk[2:34], dtype=np.int8)
        out[b*32:(b+1)*32] = q.astype(np.float64) * np.float64(np.float32(d))
    return out

def main():
    path = sys.argv[1]
    tname = sys.argv[2] if len(sys.argv)>2 else 'blk.0.attn_q.weight'
    ver, meta, tensors, data_off, align = parse(path)
    ti = tensors[tname]
    tn, be, bb = GGML[ti['ttype']]
    dims = ti['dims']                      # ggml ne order: ne[0] fastest
    assert tn=='Q8_0', tn
    k_in, n_out = int(dims[0]), int(dims[1])
    n_blocks = k_in//32
    row_bytes = n_blocks*bb
    abs_off = data_off + ti['off']
    print(f'file       : {path}', file=sys.stderr)
    print(f'gguf ver   : {ver}  align {align}  data_off {data_off}', file=sys.stderr)
    print(f'tensor     : {tname} type {tn} ne {dims} -> [n_out={n_out}, k_in={k_in}]', file=sys.stderr)
    print(f'abs offset : {abs_off}  row_bytes {row_bytes}', file=sys.stderr)

    rows = [0, 1, 7, n_out//2, n_out-1]
    with open(path,'rb') as f:
        golden = {}
        for rw in rows:
            f.seek(abs_off + rw*row_bytes)
            buf = f.read(row_bytes)
            deq = q8_0_dequant_row(buf, n_blocks)
            golden[rw] = dict(
                first16=[float(x) for x in deq[:16]],
                last16=[float(x) for x in deq[-16:]],
                sum=float(deq.sum()),
                sumsq=float((deq*deq).sum()),
                blk0_d=float(np.frombuffer(buf[0:2],dtype='<f2')[0]),
                blk0_q=[int(x) for x in np.frombuffer(buf[2:34],dtype=np.int8)],
                raw34=buf[:34].hex(),
            )
        # a full-tensor reference matmul against a deterministic activation
        f.seek(abs_off)
        allb = f.read(n_out*row_bytes)
        W = np.empty((n_out, k_in), dtype=np.float64)
        for rw in range(n_out):
            W[rw] = q8_0_dequant_row(allb[rw*row_bytes:(rw+1)*row_bytes], n_blocks)
        # deterministic activation: a[j] = sin(j*0.01) (f32-rounded)
        a = np.sin(np.arange(k_in)*0.01).astype(np.float32).astype(np.float64)
        ref = W @ a
        golden['matmul'] = dict(
            desc='a[j]=(f32)sin(j*0.01); ref[n]=sum_j dequant(W)[n,j]*a[j] in f64',
            n_out=n_out, k_in=k_in,
            first8=[float(x) for x in ref[:8]],
            l2=float(np.sqrt((ref*ref).sum())),
            absmax=float(np.abs(ref).max()),
        )
        golden['meta'] = dict(tensor=tname, n_out=n_out, k_in=k_in,
                              abs_offset=abs_off, row_bytes=row_bytes)
    print(json.dumps(golden, indent=1))

if __name__ == "__main__":
    main()
