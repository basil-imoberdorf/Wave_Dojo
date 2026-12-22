import taichi as ti, numpy as np
ti.init(arch=ti.cuda, log_level=ti.WARN)
N = 256 * 64; a = ti.field(ti.f32, N); b = ti.field(ti.f32, N)
@ti.kernel
def go():
    ti.loop_config(block_dim=256)
    for i in range(N):
        s = ti.simt.block.SharedArray((256,), ti.f32); j = i % 256
        s[j] = a[i]; ti.simt.block.sync(); b[i] = s[(j + 1) % 256]
x = np.random.rand(N).astype(np.float32); a.from_numpy(x); go()
y = x.reshape(-1, 256); print("shared memory in Taichi works:", np.array_equal(b.to_numpy().reshape(-1, 256), np.roll(y, -1, 1)))
