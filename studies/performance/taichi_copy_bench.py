import time, ctypes, numpy as np, taichi as ti
from wave_dojo.solver.taichi_solver import initialize_taichi
from wave_dojo.solver import cuda_memory as cm
initialize_taichi(); P=time.perf_counter
for n in (1104, 2208, 4256):
    b=ti.FieldsBuilder(); f=[ti.field(ti.f32) for _ in range(3)]
    for x in f: b.dense(ti.ij,(n,n)).place(x)
    tree=b.finalize()
    a=np.random.rand(n,n).astype(np.float32); size=a.nbytes
    def timeit(name, g, k=7):
        g(); T=[]
        for _ in range(k): t=P(); g(); T.append((P()-t)*1e3)
        print(f"  {name:42s} {np.median(T):7.2f} ms ({min(T):.2f}-{max(T):.2f})", flush=True)
    t=P(); ad=[cm.field_address(x) for x in f]; ti.sync(); print(n, "addresses (3 compiles)", round((P()-t)*1e3), "ms; contiguous")
    f[0].from_numpy(a); out=np.empty_like(a); cm.copy_to_host(out, ad[0]); assert np.array_equal(out,a)
    timeit("Taichi from_numpy + sync", lambda:(f[0].from_numpy(a), ti.sync()))
    timeit("Taichi to_numpy", lambda: f[0].to_numpy())
    timeit("Taichi fill + sync", lambda:(f[0].fill(0.0), ti.sync()))
    timeit("driver HtoD, pageable", lambda:(cm.copy_to_gpu(ad[0], a), ti.sync()))
    keep=[]
    timeit("driver DtoH, new np.empty (page faults)", lambda:(keep.append(np.empty_like(a)), cm.copy_to_host(keep[-1], ad[0]))); keep.clear()
    timeit("driver DtoH, reused pageable array", lambda: cm.copy_to_host(out, ad[0]))
    p=ctypes.c_void_p(); t=P(); cm._check(cm._cuda().cuMemAllocHost_v2(ctypes.byref(p), size)); ta=(P()-t)*1e3
    pin=np.ctypeslib.as_array((ctypes.c_float*(n*n)).from_address(p.value)).reshape(n,n)
    print(f"  pinned allocation {ta:.1f} ms")
    timeit("driver DtoH, pinned", lambda: cm.copy_to_host(pin, ad[0]))
    timeit("driver HtoD, pinned", lambda:(cm.copy_to_gpu(ad[0], pin), ti.sync()))
    timeit("driver DtoD", lambda:(cm.copy_on_gpu(ad[1], ad[0], size), ti.sync()))
    timeit("driver memset", lambda:(cm.clear(ad[0], size), ti.sync()))
    del pin; cm._cuda().cuMemFreeHost(p); tree.destroy()
