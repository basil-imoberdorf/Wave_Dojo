// Wave Dojo step kernel in CUDA C with temporal blocking (prototype).
// One block of threads loads a tile (halo included) into the SM's shared memory, advances it
// `steps` <= K time steps there, and writes back the part of the tile that is still exact.
// Compile-time: K (most steps per launch), SX, SY (tile with halo, cells), RX (thread rows).
#define HALO (2 * K)             // the stencil reaches 2 cells per step
#define TX (SX - 2 * HALO)       // cells written per tile along x
#define TY (SY - 2 * HALO)
#define CELLS_PER_THREAD (SX / RX)
#define THREADS (RX * SY)
#define TWO_PI 6.283185307179586f
#define PI_F 3.141592653589793f

typedef unsigned short u16;
typedef unsigned int u32;

struct SourceSignal {            // one per Source
    int kind; u32 phase_increment; u32 phase_offset; int start_integer;
    float start_fraction, phase_per_step, ramp_phase, envelope_width, envelope_centre;
};
struct SourceEntry { int source; float strength, value_strength, delay; };
struct TileSource { u16 row, column; int entry_start, entry_end; };  // one Source cell in one tile

struct StepArguments {
    const float *current, *previous;      // u^n, u^(n-1)
    float *next_current, *next_previous;  // u^(n+steps), u^(n+steps-1)
    float *intensity;
    const u16 *code;                      // 12 bits palette index, 4 bits "drop this +-2 neighbour"
    const float2 *palette;                // (C, d_m)
    const float *sponge_x, *sponge_y;
    const int *tile_source_start;         // CSR over all tiles, 0 if no Source is active
    const TileSource *tile_sources;
    const SourceEntry *entries;
    const SourceSignal *signals;
    int cells_x, cells_y, tile_x, tile_y, tiles_y, step_number, steps;
    float intensity_rate;
};

__device__ __forceinline__ float source_increment(const StepArguments &a, const TileSource &cell, int n) {
    float total = 0.0f;
    for (int e = cell.entry_start; e < cell.entry_end; ++e) {
        const SourceEntry entry = a.entries[e];
        const SourceSignal s = a.signals[entry.source];
        const float phase = (float)((u32)n * s.phase_increment + s.phase_offset) * (TWO_PI / 4294967296.0f) - entry.delay;
        const float theta = ((float)(n - s.start_integer) - s.start_fraction) * s.phase_per_step - entry.delay;
        float rate = 0.0f, value = 0.0f;
        if (theta >= 0.0f) {
            if (s.kind == 0) {
                float ramp = 1.0f, ramp_rate = 0.0f;
                if (theta < s.ramp_phase) {
                    const float angle = PI_F / (2.0f * s.ramp_phase);
                    const float sine = sinf(angle * theta);
                    ramp = sine * sine;
                    ramp_rate = angle * sinf(2.0f * angle * theta);
                }
                rate = cosf(phase) * ramp + sinf(phase) * ramp_rate;
                value = sinf(phase) * ramp;
            } else if (s.kind == 1) {
                const float offset = theta - s.envelope_centre;
                if (offset <= PULSE_CUTOFF * s.envelope_width) {
                    const float w2 = s.envelope_width * s.envelope_width;
                    const float envelope = expf(-offset * offset / (2.0f * w2));
                    rate = (cosf(phase) - offset / w2 * sinf(phase)) * envelope;
                    value = sinf(phase) * envelope;
                }
            } else if (theta <= TWO_PI) {
                rate = 0.5f * (cosf(theta) - cosf(2.0f * theta));
                const float h = sinf(0.5f * theta);
                value = sinf(theta) * h * h;
            }
        }
        total += entry.strength * rate;
        if (entry.value_strength != 0.0f) total += entry.value_strength * value;
    }
    return total;
}

extern __shared__ float pool[];
#define U(level, r, c) pool[((level) * SX + (r)) * SY + (c)]

extern "C" __global__ __launch_bounds__(THREADS) void tile_step(StepArguments a) {
    const int column = threadIdx.x, first_row = threadIdx.y;
    const int tile_x = a.tile_x + blockIdx.y, tile_y = a.tile_y + blockIdx.x;
    const int X = a.cells_x, Y = a.cells_y;
    const int plain_y = tile_y * TY - HALO + column;       // not wrapped yet
    int gy = plain_y % Y; if (gy < 0) gy += Y;
    const bool inner_column = column >= HALO && column < SY - HALO && plain_y < Y;
    const float damping_y = a.sponge_y[gy];
    float C[CELLS_PER_THREAD], reciprocal[CELLS_PER_THREAD], keep[CELLS_PER_THREAD], I[CELLS_PER_THREAD];
    u32 drop = 0;                                          // 4 bits per owned cell
    int gx[CELLS_PER_THREAD];
#pragma unroll
    for (int m = 0; m < CELLS_PER_THREAD; ++m) {
        const int row = first_row + m * RX;
        const int plain_x = tile_x * TX - HALO + row;
        int x = plain_x % X; if (x < 0) x += X;
        const bool inner = inner_column && row >= HALO && row < SX - HALO && plain_x < X;
        const size_t cell = (size_t)x * Y + gy;
        const u32 code = a.code[cell];
        const float2 material = a.palette[code & 0xFFF];
        const float d = (a.sponge_x[x] + damping_y) + material.y;
        drop |= (code >> 12) << (4 * m);
        C[m] = material.x;
        reciprocal[m] = 1.0f / (1.0f + d);
        keep[m] = 1.0f - d;
        U(0, row, column) = a.current[cell];
        U(1, row, column) = a.previous[cell];
        gx[m] = inner ? x : -1;
        I[m] = inner ? a.intensity[cell] : 0.0f;
    }
    int source_first = 0, source_end = 0;
    if (a.tile_source_start) {
        const int t = tile_x * a.tiles_y + tile_y;
        source_first = a.tile_source_start[t]; source_end = a.tile_source_start[t + 1];
    }
    __syncthreads();
    int now = 0;                                           // pool level holding u^(n+j-1)
    for (int j = 1; j <= a.steps; ++j) {
        const int margin = 2 * j;
        const bool average = j > 1 && ((a.step_number + j - 1) & 1) == 0;  // I takes in u^(n+j-1)
        const bool column_valid = column >= margin && column < SY - margin;
        if (column_valid) {
#pragma unroll
            for (int m = 0; m < CELLS_PER_THREAD; ++m) {
                const int row = first_row + m * RX;
                if (row < margin || row >= SX - margin) continue;
                const float centre = U(now, row, column);
                const float near_sum = U(now, row + 1, column) + U(now, row - 1, column) + U(now, row, column + 1) + U(now, row, column - 1);
                const u32 bits = drop >> (4 * m);
                const float east = (bits & 1) ? 0.0f : U(now, row + 2, column);
                const float west = (bits & 2) ? 0.0f : U(now, row - 2, column);
                const float north = (bits & 4) ? 0.0f : U(now, row, column + 2);
                const float south = (bits & 8) ? 0.0f : U(now, row, column - 2);
                const float far_sum = east + west + north + south;
                const float laplacian = fmaf(FAR_WEIGHT, far_sum, fmaf(NEAR_WEIGHT, near_sum, (2.0f * CENTRE_WEIGHT) * centre));
                const float sum = fmaf(C[m], laplacian, fmaf(-keep[m], U(now ^ 1, row, column), 2.0f * centre));
                U(now ^ 1, row, column) = sum * reciprocal[m];
                if (average) I[m] = fmaf(a.intensity_rate, centre * centre - I[m], I[m]);
            }
        }
        __syncthreads();
        if (source_end > source_first) {
            for (int s = source_first + first_row * SY + column; s < source_end; s += THREADS) {
                const TileSource cell = a.tile_sources[s];
                U(now ^ 1, cell.row, cell.column) += source_increment(a, cell, a.step_number + j - 1);
            }
            __syncthreads();
        }
        now ^= 1;
    }
    const bool average = ((a.step_number + a.steps) & 1) == 0;
#pragma unroll
    for (int m = 0; m < CELLS_PER_THREAD; ++m) {
        if (gx[m] < 0) continue;
        const int row = first_row + m * RX;
        const size_t cell = (size_t)gx[m] * Y + gy;
        const float centre = U(now, row, column);
        a.next_current[cell] = centre;
        a.next_previous[cell] = U(now ^ 1, row, column);
        if (average) I[m] = fmaf(a.intensity_rate, centre * centre - I[m], I[m]);
        a.intensity[cell] = I[m];
    }
}

// ============================================
// RENDERING: port of taichi_solver._render (its two loops), and of _sample_bilinear
// ============================================
struct RenderArguments {
    const float *source; u32 *output; const u32 *table; u32 *largest;
    int cells_x, cells_y, width, height, samples, table_size;
    float grid_left, grid_bottom, step_x, step_y, left, bottom, right, top, low, scale, divisor;
};
#define OUTSIDE 0xFFFFFFFFu
__device__ __forceinline__ float bilinear(const float *f, int X, int Y, float x, float y) {
    const int ix = min((int)floorf(x), X - 1), iy = min((int)floorf(y), Y - 1);
    const int jx = min(ix + 1, X - 1), jy = min(iy + 1, Y - 1);
    const float wx = x - (float)ix, wy = y - (float)iy;
    const size_t a = (size_t)ix * Y, b = (size_t)jx * Y;
    return (1.0f - wx) * ((1.0f - wy) * f[a + iy] + wy * f[a + jy]) + wx * ((1.0f - wy) * f[b + iy] + wy * f[b + jy]);
}
extern "C" __global__ void render_values(RenderArguments a) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= a.width || row >= a.height) return;
    const float centre_x = a.grid_left + ((float)column + 0.5f) * a.step_x, centre_y = a.grid_bottom + ((float)row + 0.5f) * a.step_y;
    u32 bits = OUTSIDE;
    if (centre_x >= a.left && centre_x <= a.right && centre_y >= a.bottom && centre_y <= a.top) {
        float total = 0.0f;
        for (int j = 0; j < a.samples; ++j) {
            float y = a.grid_bottom + ((float)row + ((float)j + 0.5f) / (float)a.samples) * a.step_y;
            y = fminf(fmaxf(fminf(fmaxf(y, a.bottom), a.top) - 0.5f, 0.0f), (float)(a.cells_y - 1));
            for (int i = 0; i < a.samples; ++i) {
                float x = a.grid_left + ((float)column + ((float)i + 0.5f) / (float)a.samples) * a.step_x;
                x = fminf(fmaxf(fminf(fmaxf(x, a.left), a.right) - 0.5f, 0.0f), (float)(a.cells_x - 1));
                total += bilinear(a.source, a.cells_x, a.cells_y, x, y);
            }
        }
        const float value = total * (1.0f / (float)(a.samples * a.samples));
        const u32 magnitude = __float_as_uint(fabsf(value));   // ordered like the floats
        if (magnitude > *(volatile u32 *)a.largest) atomicMax(a.largest, magnitude);
        bits = __float_as_uint(value);
    }
    a.output[row * a.width + column] = bits;
}
extern "C" __global__ void render_colours(RenderArguments a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.width * a.height) return;
    float low = a.low, scale = a.scale;
    const float largest = __uint_as_float(*a.largest);
    if (a.divisor > 0.0f && largest / a.divisor >= SMALLEST_RANGE) {
        const float high = largest / a.divisor;
        if (low < 0.0f) low = -high;
        scale = 1.0f / (high - low);
    }
    const u32 bits = a.output[i];
    u32 colour = 0;
    if (bits != OUTSIDE) {
        const float scaled = fminf(fmaxf((__uint_as_float(bits) - low) * scale, 0.0f), 1.0f);
        const int index = (int)(scaled * (float)(a.table_size - 1) + 0.5f);
        colour = a.table[min(max(index, 0), a.table_size - 1)];
    }
    a.output[i] = colour;
}
extern "C" __global__ void sample_line(const float *f, const float *x, const float *y, float *out, int X, int Y, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = bilinear(f, X, Y, x[i], y[i]);
}
