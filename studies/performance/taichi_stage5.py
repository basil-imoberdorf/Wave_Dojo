"""On top of stage 4, as monkey patches: Checkpoints kept in GPU memory, and the Medium checked and turned into
a palette by parallel Numba loops. Whole Precompute, against stage 4 and against the present solver."""
import time, statistics, ctypes, numpy as np, taichi as ti
from pathlib import Path
from numba import njit, prange
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import prepare_rasterizer
import wave_dojo.solver.taichi_solver as new, wave_dojo.solver.taichi_solver_before as old
import wave_dojo.solver.interface as itf
from wave_dojo.solver import cuda_memory as cm, SolverState
import wave_dojo.app.checkpoints as cp, wave_dojo.app.simulation as sm, wave_dojo.solver.medium_palette as mp
from wave_dojo.app.calibration import load_calibration, default_calibration_path
T=time.perf_counter
arch=new.initialize_taichi(); prepare_rasterizer(); cal=load_calibration(default_calibration_path(), arch.name)

class GpuState:
    """A Checkpoint in GPU memory."""
    def __init__(self, solver):
        self.size=4*solver.shape[0]*solver.shape[1]; self.shape=solver.shape; self.step_number=solver._step_number; self.box=solver._active_box
        a=ctypes.c_uint64(); cm._check(cm._cuda().cuMemAlloc_v2(ctypes.byref(a), 3*self.size)); self.address=a.value
        for i,f in enumerate((solver._field, solver._previous_field, solver._intensity)): cm.copy_on_gpu(self.address+i*self.size, solver._addresses[f], self.size)
    def __del__(self): cm._cuda().cuMemFree_v2(self.address)
    @property
    def nbytes(self): return 0
    def to_host(self):
        A=[np.empty(self.shape,np.float32) for _ in range(3)]
        for i,x in enumerate(A): cm.copy_to_host(x, self.address+i*self.size)
        return SolverState(step_number=self.step_number, field=A[0], previous_field=A[1], intensity=A[2])
class GpuCheckpointSolver(new.TaichiSolver):
    def set_state(self, s):
        if not isinstance(s, GpuState): return super().set_state(s)
        self._set_buffer_roles(s.step_number); self._step_number=s.step_number; self._active_box=s.box
        for i,f in enumerate((self._field, self._previous_field, self._intensity)): cm.copy_on_gpu(self._addresses[f], s.address+i*s.size, s.size)
class GpuStore(cp.CheckpointStore):
    def add(self, state): self._states.append(state)
class GpuSimulation(sm.Simulation): pass

@njit(cache=True, nogil=True, parallel=True)
def checked_copy(a, out):
    nx,ny=a.shape; lo=np.empty(nx,np.float32); hi=np.empty(nx,np.float32); bad=np.zeros(nx,np.uint8)
    for i in prange(nx):
        l=np.float32(np.inf); h=np.float32(-np.inf); b=False
        for j in range(ny):
            v=a[i,j]; out[i,j]=v; b|=not np.isfinite(v)
            if v<l: l=v
            if v>h: h=v
        lo[i]=l; hi[i]=h; bad[i]=b
    return lo.min(), hi.max(), bad.any()
plain=itf._read_only_float32
def fast(name, values, shape):
    a=np.asarray(values)
    if a.dtype!=np.float32 or a.ndim!=2 or not a.flags.c_contiguous or (shape is not None and a.shape!=shape): return plain(name, values, shape)
    out=np.empty_like(a); lo,hi,bad=checked_copy(a,out)
    if bad: raise ValueError(name)
    out.setflags(write=False); return out

@njit(cache=True, nogil=True, parallel=True)
def build_parallel(c, d, index, pc, pd, chunks):
    nx,ny=c.shape; size=pc.size
    locc=np.zeros((chunks,size),np.float32); locd=np.zeros((chunks,size),np.float32); counts=np.ones(chunks,np.int64)
    for k in prange(chunks):
        lo=nx*k//chunks; hi=nx*(k+1)//chunks
        counts[k]=mp._build(c[lo:hi], d[lo:hi], index[lo:hi], locc[k], locd[k])
    if counts.min()<0: return -1
    count=1; remap=np.zeros((chunks,size),np.uint8)
    for k in range(chunks):
        for e in range(1,counts[k]):
            f=-1
            for q in range(1,count):
                if pc[q]==locc[k,e] and pd[q]==locd[k,e]: f=q; break
            if f<0:
                if count==size: return -1
                f=count; pc[f]=locc[k,e]; pd[f]=locd[k,e]; count+=1
            remap[k,e]=f
    for k in prange(chunks):
        lo=nx*k//chunks; hi=nx*(k+1)//chunks
        for i in range(lo,hi):
            for j in range(ny): index[i,j]=remap[k,index[i,j]]
    return count
def fast_palette(c, d):
    index=np.empty(c.shape,np.uint8); pc=np.zeros(256,np.float32); pd=np.zeros(256,np.float32)
    if build_parallel(np.ascontiguousarray(c), np.ascontiguousarray(d), index, pc, pd, 8)>0: return index, pc, pd
    return mp.medium_palette(c,d)

def patch(on_cpu, on_gpu):
    itf._read_only_float32 = fast if on_cpu else plain
    new.medium_palette = fast_palette if on_cpu else mp.medium_palette
    sm.CheckpointStore = GpuStore if on_gpu else cp.CheckpointStore
    GpuCheckpointSolver.get_state = (lambda self: GpuState(self)) if on_gpu else new.TaichiSolver.get_state
EX=Path(__file__).parent.parent/"repo_taichi/examples"
for ex in ("plano_convex_lens","plano_convex_lens_2048"):
    p=load_project(EX/f"{ex}.json")
    V={"present solver":(old.TaichiSolver,0,0),"stage 4":(GpuCheckpointSolver,0,0),"+ parallel Medium/palette":(GpuCheckpointSolver,1,0),"+ Checkpoints on the GPU":(GpuCheckpointSolver,1,1)}
    S={}; R={k:[] for k in V}; seek={}
    for k,(c,a,b) in V.items(): patch(a,b); S[k]=sm.Simulation(cal,c); S[k].precompute(p); S[k].precompute(p)
    for _ in range(7):
        for k,(c,a,b) in V.items(): patch(a,b); R[k].append(S[k].precompute(p).elapsed_time*1e3)
    ref=None
    for k,(c,a,b) in V.items():
        patch(a,b); st=[x.to_host() if isinstance(x,GpuState) else x for x in S[k]._store._states]; q=[]
        for _ in range(7): S[k].solver.set_state(S[k]._store._states[-1]); S[k].solver.synchronize(); 
        for _ in range(7): t=T(); S[k].solver.set_state(S[k]._store._states[-1]); S[k].solver.synchronize(); q.append((T()-t)*1e3)
        S[k].solver.step(50); patch(a,0); st.append(S[k].solver.get_state()); 
        if ref is None: ref=st
        same=all(x.is_identical_to(y) for x,y in zip(ref,st,strict=True))
        print(f"{ex} {k:28s} {statistics.median(R[k]):7.0f} ms ({min(R[k]):.0f}-{max(R[k]):.0f}), load a Checkpoint {statistics.median(q):.2f} ms, same bits {same}", flush=True)
    patch(0,0)
    for s in S.values(): s.close()
