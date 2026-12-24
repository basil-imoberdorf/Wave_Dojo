// The programs that the CudaSolver runs on the GPU, in CUDA C (SPEC §3.3, §3.5, §3.6, §4; ADR 0007).
//
//   tile_step        advances the waves by up to STEPS_PER_LAUNCH time steps
//   render_values      \ draw a Frame: first a value per pixel, interpolated between the cells
//   render_raw_values  | or that of one cell as it is,
//   render_colours     / then its colour
//   sample_line      reads values along a line, for Probes
//
// AFTER A CHANGE HERE, compile again:  uv run python -m wave_dojo.solver.compile_kernels
// The application loads the result, wave_kernels.ptx, and never this file. A test fails when the
// two don't belong together.
//
// THE GPU IN FIVE SENTENCES
// - A kernel is a function that many threads run at the same time, each with other indices.
// - Threads come in blocks. A launch starts a grid of blocks (blockIdx), each with the same number
//   of threads (threadIdx), and the blocks run in any order.
// - GPU memory holds everything, but reading it is what limits the speed of a wave solver.
// - Shared memory is small (48 KiB per block) but many times as fast. Only the threads of one block
//   see it, and its content is gone when the block ends.
// - Registers are a thread's own variables. They are faster still, but there are only about 80.
//
// THE SAME BITS ON EVERY RUN
// Every number that the solver keeps is computed by one thread, in a fixed order of operations, so
// a run can be repeated exactly (ADR 0002). fmaf(a, b, c) is a·b + c with a single rounding. It is
// written out wherever it is wanted, and the compiler must not form its own (--fmad=false), because
// it could then round differently from one place to another.
//
// CONSTANTS IN CAPITALS that aren't defined here come from Python (cuda_kernels.py), so that each
// has only one definition. The structs have a twin there, field by field. The static_asserts below
// notice when their sizes differ.
//
// Units are in brackets. [u] is the unit of the wave field, and [-] marks a pure number.

typedef unsigned short uint16;
typedef unsigned int uint32;

#define PI_FLOAT 3.141592653589793f
#define TWO_PI_FLOAT 6.283185307179586f


// ============================================
// THE TIME STEP
// ============================================
//
// In grid units, for every cell (scheme.py):
//
//     u^(n+1) = (2 u^n - (1 - d) u^(n-1) + C L u^n) / (1 + d) + s^n
//     I^(n+1) = I^n + rate ((u^(n+1))² - I^n)          only if n + 1 is even
//
//     C  [-]  c²Δt²/dx²: the material's 1/n² times a constant. 0 in reflective cells
//     d  [-]  σΔt/2: the damping, d = (d_x + d_y) + d_m from the Sponge Layer and the Material
//     L  [-]  the fourth-order Laplacian times dx², which reaches two cells along each axis
//     s  [u]  what the Sources add
//
// SEVERAL STEPS PER VISIT TO THE MEMORY
// One step moves about 20 bytes per cell through the GPU memory and does very little arithmetic with
// them. So the memory sets the speed. The remedy is to read a piece of the grid once and to advance
// it by several steps in shared memory and registers before writing it back. Six steps then move
// about 37 bytes per cell instead of 120.
//
// The piece is a TILE of 64 x 96 cells, and one block of threads works on it. A cell's new value
// depends on neighbours up to two cells away. At the border of the tile those are missing, so with
// every step the values go wrong two cells further inwards:
//
//     +-----------------------------+    After 6 steps, 12 cells on each side are wrong (the halo).
//     |  halo, 12 cells             |    The INNER 40 x 72 cells are still exact, and only they are
//     |    +-------------------+    |    written back.
//     |    |                   |    |
//     |    |  inner, 40 x 72   |    |    The inner parts of all tiles cover the grid without gap or
//     |    |                   |    |    overlap. The halos do overlap. So on average a cell is read
//     |    +-------------------+    |    2.1 times and computed 1.6 times. That is the price, and most
//     |                             |    of it is arithmetic, of which there is plenty.
//     +-----------------------------+
//
// The tiles don't see each other's work: all read u^n and u^(n-1) from one pair of arrays and write
// to another pair. Fewer steps than six work the same way and cost almost as much.
//
// Cell indices wrap around at the end of the grid. On an axis that isn't periodic the outermost
// cells are reflective, so nothing gets through there (SPEC §3.4). On a grid smaller than a tile, the
// same cell appears in the tile several times. All copies are computed alike, and one is written.

#define HALO_CELLS (2 * STEPS_PER_LAUNCH)                  // [cells]
#define INNER_CELLS_X (TILE_CELLS_X - 2 * HALO_CELLS)      // [cells]
#define INNER_CELLS_Y (TILE_CELLS_Y - 2 * HALO_CELLS)      // [cells]
#define THREADS_PER_BLOCK ((TILE_CELLS_X / CELLS_PER_THREAD) * TILE_CELLS_Y)

// A cell's material code: the lower bits number its Material (its C and d_m are in a table), and the
// four bits above say which ±2 neighbours to leave out, because the ±1 neighbour between is
// reflective (SPEC §3.3). 2 bytes instead of 8 for C and d_m, and no look at the neighbours' C.
#define MATERIAL_NUMBER_MASK ((1u << MATERIAL_NUMBER_BITS) - 1u)
#define LEAVE_OUT_EAST 1u                                  // the neighbour at ix + 2
#define LEAVE_OUT_WEST 2u                                  // ix - 2
#define LEAVE_OUT_NORTH 4u                                 // iy + 2
#define LEAVE_OUT_SOUTH 8u                                 // iy - 2
#define LEAVE_OUT_BITS 4

// The time signal of one Source (sources.GridSource)
struct SourceSignal {
    int kind;                  // CONTINUOUS_WAVE, PULSE or WAVE_PACKET
    uint32 phase_increment;    // [2π / 2^32] oscillation phase per step
    uint32 phase_offset;       // [2π / 2^32] oscillation phase at step 0
    int start_integer;         // [steps] the start time, whole part
    float start_fraction;      // [steps] and the rest
    float phase_per_step;      // [rad] ωΔt
    float ramp_phase;          // [rad] ωT_r, Continuous Wave
    float envelope_width;      // [rad] ωτ, Pulse
    float envelope_centre;     // [rad] ωt₀, Pulse
};

// What one Source does in one cell
struct SourceEntry {
    int source;                // number of its SourceSignal
    float strength;            // [u] added per unit of ds/dθ
    float value_strength;      // [u] added per unit of s, 0 unless the Source is one-sided
    float delay;               // [rad] later than the Source by this phase (a focused beam)
};

// One Source cell as it appears in one tile
struct TileSourceCell {
    uint16 local_x, local_y;   // [cells] from the tile's corner, halo included
    int entry_start, entry_end;  // its SourceEntries: entry_start <= i < entry_end
};

struct StepArguments {
    const float *field;                     // [u] u^n of every cell
    const float *previous_field;            // [u] u^(n-1)
    float *next_field;                      // [u] receives u^(n + step_count)
    float *next_previous_field;             // [u] receives u^(n + step_count - 1)
    float *intensity;                       // [u²] I, updated in place
    const uint16 *material_codes;           // per cell, see above
    const float2 *materials;                // [-] per Material number: x is C, y is d_m
    const float *sponge_half_damping_x;     // [-] d_x per column ix of the grid
    const float *sponge_half_damping_y;     // [-] d_y per row iy
    const int *tile_source_starts;          // per tile the first of its TileSourceCells, or null
    const TileSourceCell *tile_source_cells;  // sorted by tile
    const SourceEntry *source_entries;      // sorted by cell
    const SourceSignal *source_signals;     // per Source
    int cells_x, cells_y;                   // [cells] grid shape. A cell's index is ix cells_y + iy
    int first_tile_x, first_tile_y;         // the first tile of this launch
    int tiles_y;                            // tiles along y in the whole grid
    int step_number;                        // [-] n
    int step_count;                         // [-] steps of this launch, 1 to STEPS_PER_LAUNCH
    float intensity_rate;                   // [-] 2Δt/τ_I
};

static_assert(sizeof(SourceSignal) == SOURCE_SIGNAL_BYTES, "SourceSignal differs from Python's");
static_assert(sizeof(SourceEntry) == SOURCE_ENTRY_BYTES, "SourceEntry differs from Python's");
static_assert(sizeof(TileSourceCell) == TILE_SOURCE_CELL_BYTES, "TileSourceCell differs from Python's");
static_assert(sizeof(StepArguments) == STEP_ARGUMENTS_BYTES, "StepArguments differs from Python's");


// An index that may lie outside the grid, wrapped into 0 ... cells - 1.
__device__ __forceinline__ int wrapped(int index, int cells) {
    const int remainder = index % cells;                   // C keeps the sign: -1 % 5 is -1
    return remainder < 0 ? remainder + cells : remainder;
}


// What all Sources add to u^(n+1) in one cell at the step from n = step_number [u].
// The same formulas in float64: signal_rate and signal_value in sources.py.
__device__ __forceinline__ float source_increment(const StepArguments &a, const TileSourceCell &cell,
                                                  int step_number) {
    float total = 0.0f;                                    // [u]
    for (int index = cell.entry_start; index < cell.entry_end; ++index) {
        const SourceEntry entry = a.source_entries[index];
        const SourceSignal signal = a.source_signals[entry.source];

        // The phase of the oscillation, counted in whole units of 2π / 2^32. The sum overflows
        // exactly once per period, which is what a phase should do. So it stays exact however long
        // the run is, where a time in float32 would lose digits.
        const uint32 phase_count = (uint32)step_number * signal.phase_increment + signal.phase_offset;
        const float phase = (float)phase_count * (TWO_PI_FLOAT / 4294967296.0f) - entry.delay;  // [rad]
        // The phase since the Source has started, for the envelopes. It is small wherever they
        // change, so float32 is enough.
        const float theta = ((float)(step_number - signal.start_integer) - signal.start_fraction)
                            * signal.phase_per_step - entry.delay;  // [rad]

        float rate = 0.0f;                                 // [-] ds/dθ
        float value = 0.0f;                                // [-] s
        if (theta >= 0.0f) {
            if (signal.kind == CONTINUOUS_WAVE) {
                float ramp = 1.0f, ramp_rate = 0.0f;       // [-] r and dr/dθ
                if (theta < signal.ramp_phase) {
                    const float angle_rate = PI_FLOAT / (2.0f * signal.ramp_phase);
                    const float sine = sinf(angle_rate * theta);
                    ramp = sine * sine;
                    ramp_rate = angle_rate * sinf(2.0f * angle_rate * theta);
                }
                rate = cosf(phase) * ramp + sinf(phase) * ramp_rate;
                value = sinf(phase) * ramp;
            } else if (signal.kind == PULSE) {
                const float offset = theta - signal.envelope_centre;  // [rad]
                if (offset <= PULSE_CUTOFF_IN_WIDTHS * signal.envelope_width) {
                    const float width_squared = signal.envelope_width * signal.envelope_width;
                    const float envelope = expf(-offset * offset / (2.0f * width_squared));
                    rate = (cosf(phase) - offset / width_squared * sinf(phase)) * envelope;
                    value = sinf(phase) * envelope;
                }
            } else if (theta <= TWO_PI_FLOAT) {            // WAVE_PACKET, one period long
                const float half_sine = sinf(0.5f * theta);
                rate = 0.5f * (cosf(theta) - cosf(2.0f * theta));
                value = sinf(theta) * half_sine * half_sine;
            }
        }
        total += entry.strength * rate;
        if (entry.value_strength != 0.0f) total += entry.value_strength * value;
    }
    return total;
}


// One tile, step_count steps. The blocks of a launch form a grid over the tiles, with blockIdx.y
// along the grid's x axis and blockIdx.x along its y axis (cells that follow each other along y are
// neighbours in memory).
//
// WHO DOES WHAT, and why it is fast. A thread owns CELLS_PER_THREAD = 8 cells that follow each other
// along x, at one local_y. It keeps everything about them in its registers for the whole launch:
// u^n, u^(n-1), I and the material. Shared memory only carries u^n, because that is all that other
// threads need to see. With every value in shared memory the kernel ran at 24 to 32 instead of 43 to
// 46 G cell-updates/s. MEASURE AFTER EVERY CHANGE of this structure (benchmarks/bench_solver.py):
// with one value too many per cell the registers don't suffice, and the speed drops by a third.
extern "C" __global__ __launch_bounds__(THREADS_PER_BLOCK) void tile_step(StepArguments a) {
    // u^n of the whole tile at two steps: one is read while the other is written. 48 KiB.
    __shared__ float waves[2][TILE_CELLS_X][TILE_CELLS_Y];  // [u]

    const int tile_x = a.first_tile_x + blockIdx.y;
    const int tile_y = a.first_tile_y + blockIdx.x;
    const int first_local_x = threadIdx.y * CELLS_PER_THREAD;  // [cells] this thread's first cell
    const int local_y = threadIdx.x;                       // [cells]
    // Position in the grid, before wrapping. Negative in the halo of the first tiles.
    const int first_plain_x = tile_x * INNER_CELLS_X - HALO_CELLS + first_local_x;  // [cells]
    const int plain_y = tile_y * INNER_CELLS_Y - HALO_CELLS + local_y;  // [cells]
    const int iy = wrapped(plain_y, a.cells_y);
    // Only inner cells are written back, and of a cell that appears several times, one copy.
    const bool inner_along_y =
        local_y >= HALO_CELLS && local_y < TILE_CELLS_Y - HALO_CELLS && plain_y < a.cells_y;

    // ---- Read the tile from GPU memory ----
    float field[CELLS_PER_THREAD];                         // [u] u^n
    float previous_field[CELLS_PER_THREAD];                // [u] u^(n-1)
    float intensity[CELLS_PER_THREAD];                     // [u²]
    float step_coefficient[CELLS_PER_THREAD];              // [-] C
    float previous_weight[CELLS_PER_THREAD];               // [-] 1 - d
    float damping_factor[CELLS_PER_THREAD];                // [-] 1 / (1 + d)
    uint32 leave_out = 0;                                  // 4 bits per cell
#pragma unroll
    for (int own = 0; own < CELLS_PER_THREAD; ++own) {
        const int local_x = first_local_x + own;
        const int plain_x = first_plain_x + own;
        const int ix = wrapped(plain_x, a.cells_x);
        const size_t cell = (size_t)ix * a.cells_y + iy;
        const uint32 code = a.material_codes[cell];
        const float2 material = a.materials[code & MATERIAL_NUMBER_MASK];
        const float half_damping =
            (a.sponge_half_damping_x[ix] + a.sponge_half_damping_y[iy]) + material.y;  // [-] d
        leave_out |= (code >> MATERIAL_NUMBER_BITS) << (LEAVE_OUT_BITS * own);
        step_coefficient[own] = material.x;
        previous_weight[own] = 1.0f - half_damping;
        damping_factor[own] = 1.0f / (1.0f + half_damping);
        field[own] = a.field[cell];
        previous_field[own] = a.previous_field[cell];
        waves[0][local_x][local_y] = field[own];
        const bool inner = inner_along_y && local_x >= HALO_CELLS
                           && local_x < TILE_CELLS_X - HALO_CELLS && plain_x < a.cells_x;
        intensity[own] = inner ? a.intensity[cell] : 0.0f;  // the halo's is never used
    }
    int source_start = 0, source_end = 0;                  // this tile's Source cells
    if (a.tile_source_starts) {
        const int tile = tile_x * a.tiles_y + tile_y;
        source_start = a.tile_source_starts[tile];
        source_end = a.tile_source_starts[tile + 1];
    }
    __syncthreads();                                       // wait until every thread is here

    // ---- Advance it ----
    int now = 0;                                           // which half of waves holds u^n
    for (int step = 1; step <= a.step_count; ++step) {     // from n = step_number + step - 1
        const int next = now ^ 1;                          // the other half: 0 -> 1 -> 0 ...
        const int margin = 2 * step;                       // [cells] wrong at the tile's border now
        // Threads whose cells are all wrong already have nothing to do.
        if (local_y >= margin && local_y < TILE_CELLS_Y - margin
            && first_local_x + CELLS_PER_THREAD > margin && first_local_x < TILE_CELLS_X - margin) {
            // u^n along x: the thread's own cells and two more at each end.
            float along_x[CELLS_PER_THREAD + 4];           // [u]
            const bool has_west = first_local_x > 0;
            const bool has_east = first_local_x + CELLS_PER_THREAD < TILE_CELLS_X;
            const int east_x = first_local_x + CELLS_PER_THREAD;
            along_x[0] = has_west ? waves[now][first_local_x - 2][local_y] : 0.0f;
            along_x[1] = has_west ? waves[now][first_local_x - 1][local_y] : 0.0f;
#pragma unroll
            for (int own = 0; own < CELLS_PER_THREAD; ++own) along_x[own + 2] = field[own];
            along_x[CELLS_PER_THREAD + 2] = has_east ? waves[now][east_x][local_y] : 0.0f;
            along_x[CELLS_PER_THREAD + 3] = has_east ? waves[now][east_x + 1][local_y] : 0.0f;
#pragma unroll
            for (int own = 0; own < CELLS_PER_THREAD; ++own) {
                const int local_x = first_local_x + own;
                const float *along_y = &waves[now][local_x][local_y];  // [u] along_y[1] is north
                const float centre = along_x[own + 2];     // [u]
                const float near_sum = along_x[own + 3] + along_x[own + 1] + along_y[1] + along_y[-1];
                const uint32 bits = leave_out >> (LEAVE_OUT_BITS * own);
                const float east = (bits & LEAVE_OUT_EAST) ? 0.0f : along_x[own + 4];
                const float west = (bits & LEAVE_OUT_WEST) ? 0.0f : along_x[own];
                const float north = (bits & LEAVE_OUT_NORTH) ? 0.0f : along_y[2];
                const float south = (bits & LEAVE_OUT_SOUTH) ? 0.0f : along_y[-2];
                const float far_sum = east + west + north + south;  // [u]
                // [u] L u^n. The weight of the centre counts twice, once per axis.
                const float laplacian = fmaf(FAR_WEIGHT, far_sum,
                    fmaf(NEAR_WEIGHT, near_sum, (2.0f * CENTRE_WEIGHT) * centre));
                // [u] u^(n+1) without Sources
                const float next_value = fmaf(step_coefficient[own], laplacian,
                    fmaf(-previous_weight[own], previous_field[own], 2.0f * centre))
                    * damping_factor[own];
                previous_field[own] = centre;
                field[own] = next_value;
                waves[next][local_x][local_y] = next_value;
            }
        }
        __syncthreads();                                   // waves[next] is complete

        if (source_end > source_start) {
            // The tile's Source cells are dealt out to its threads, whoever owns the cell.
            for (int index = source_start + threadIdx.y * TILE_CELLS_Y + threadIdx.x;
                 index < source_end; index += THREADS_PER_BLOCK) {
                const TileSourceCell cell = a.tile_source_cells[index];
                const float increment = source_increment(a, cell, a.step_number + step - 1);  // [u]
                // Not adding 0 matters for the bits: -0 + 0 is +0. Whether this code runs at a step
                // without active Sources depends on the other steps of the launch.
                if (increment != 0.0f) waves[next][cell.local_x][cell.local_y] += increment;
            }
            __syncthreads();
#pragma unroll
            for (int own = 0; own < CELLS_PER_THREAD; ++own) {
                field[own] = waves[next][first_local_x + own][local_y];
            }
        }

        if ((a.step_number + step) % INTENSITY_UPDATE_INTERVAL == 0) {
#pragma unroll
            for (int own = 0; own < CELLS_PER_THREAD; ++own) {
                intensity[own] = fmaf(a.intensity_rate, field[own] * field[own] - intensity[own],
                                      intensity[own]);
            }
        }
        now = next;
    }

    // ---- Write the inner part back ----
    if (!inner_along_y) return;
#pragma unroll
    for (int own = 0; own < CELLS_PER_THREAD; ++own) {
        const int local_x = first_local_x + own;
        const int ix = first_plain_x + own;                // inner cells need no wrapping
        if (local_x < HALO_CELLS || local_x >= TILE_CELLS_X - HALO_CELLS || ix >= a.cells_x) continue;
        const size_t cell = (size_t)ix * a.cells_y + iy;
        a.next_field[cell] = field[own];
        a.next_previous_field[cell] = previous_field[own];
        a.intensity[cell] = intensity[own];
    }
}


// ============================================
// READING VALUES BETWEEN CELL CENTRES
// ============================================
//
// THE SUM OF SEVERAL WAVES. Light of several wavelengths is computed by as many solvers on the same
// grid, and shown added up (ADR 0008). The kernels below read the array of one solver, `values`, and
// add those of the others, `other_values`, which is a list of addresses in GPU memory. Each wave gets
// its own value at a point or in a pixel first, and then they are added, always in the same order.
// Without others, the operations and the bits are those of a single wave.

// The value at (x, y), interpolated bilinearly from the four nearest cell centres. x and y count in
// cells from the centre of cell (0, 0), and must lie in [0, cells - 1].
__device__ __forceinline__ float interpolated(const float *values, int cells_x, int cells_y, float x,
                                              float y) {
    const int ix = min((int)floorf(x), cells_x - 1);
    const int iy = min((int)floorf(y), cells_y - 1);
    const int next_ix = min(ix + 1, cells_x - 1);
    const int next_iy = min(iy + 1, cells_y - 1);
    const float weight_x = x - (float)ix;                  // [-]
    const float weight_y = y - (float)iy;                  // [-]
    const size_t column = (size_t)ix * cells_y;
    const size_t next_column = (size_t)next_ix * cells_y;
    return (1.0f - weight_x) * ((1.0f - weight_y) * values[column + iy]
                                + weight_y * values[column + next_iy])
           + weight_x * ((1.0f - weight_y) * values[next_column + iy]
                         + weight_y * values[next_column + next_iy]);
}


struct SampleArguments {
    const float *values;                    // [u] or [u²] u^n or I of every cell
    const float *const *other_values;       // [other_count] the same of the solvers to add
    const float *x, *y;                     // [cells] from the centre of cell (0, 0), per point
    float *output;                          // [u] or [u²] per point
    int cells_x, cells_y;                   // [cells] grid shape
    int sample_count;                       // [-]
    int other_count;                        // [-]
};
static_assert(sizeof(SampleArguments) == SAMPLE_ARGUMENTS_BYTES, "SampleArguments differs from Python's");

// One point per thread.
extern "C" __global__ void sample_line(SampleArguments a) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= a.sample_count) return;                   // the last block has threads left over
    float total = interpolated(a.values, a.cells_x, a.cells_y, a.x[index], a.y[index]);
    for (int other = 0; other < a.other_count; ++other) {
        total += interpolated(a.other_values[other], a.cells_x, a.cells_y, a.x[index], a.y[index]);
    }
    a.output[index] = total;
}


// ============================================
// DRAWING A FRAME
// ============================================
//
// The algorithm is in rendering.py, with a NumPy version (render_reference). It takes two launches,
// because the automatic range is known only when every pixel has its value. In between, the image
// holds the values themselves: a float32 and a colour both take 4 bytes.
//
// There are two kernels for the first launch, and Python picks one. A question "interpolated or not?"
// inside a single one would cost time in every pixel of every Frame, also with the answer that is
// nearly always given.
//
// LIGHT OF SEVERAL COLOURS has kernels of its own, because a pixel then has three values, the amounts
// of red, green and blue light, and no colormap. They work in the same way, with `light` in the place
// of `image` between the two launches.

struct RenderArguments {
    const float *values;                    // [u] or [u²] u^n or I of every cell
    const float *const *other_values;       // [other_count] the same of the solvers to add
    uint32 *image;                          // [width x height] values first, then colours (RGBA)
    const uint32 *colormap;                 // RGBA, from low to high
    const float *wave_light;                // [3 x (1 + other_count)] [-] red, green and blue of every wave
    float *light;                           // [3 x width x height] [u] or [u²] red, green and blue
    uint32 *largest;                        // the bits of the largest |value| in the image. Starts at 0
    int cells_x, cells_y;                   // [cells] grid shape
    int width, height;                      // [px]
    int samples_per_pixel;                  // [-] per axis
    int colormap_size;                      // [-]
    int other_count;                        // [-]
    int first_visible_x, first_visible_y;   // [-] index of the first cell of the visible Scene,
    int last_visible_x, last_visible_y;     // and of the last one. For the raw values
    float grid_left, grid_bottom;           // [cells] the view's lower left corner on the grid
    float cells_per_pixel_x, cells_per_pixel_y;  // [cells/px]
    float visible_left, visible_bottom, visible_right, visible_top;  // [cells] the visible Scene
    float low;                              // [u] or [u²] value of the first colour
    float scale;                            // [1/u] or [1/u²] 1 / (high - low)
    float automatic_divisor;                // [-] 0: use low and scale. Otherwise the range ends at
                                            // largest / automatic_divisor
};
static_assert(sizeof(RenderArguments) == RENDER_ARGUMENTS_BYTES, "RenderArguments differs from Python's");

#define OUTSIDE_THE_SCENE 0xFFFFFFFFu       // marks a pixel. No computed value has these bits

__device__ __forceinline__ float clamped(float value, float low, float high) {
    return fminf(fmaxf(value, low), high);
}


__device__ __forceinline__ bool in_the_visible_scene(const RenderArguments &a, float x, float y) {
    return x >= a.visible_left && x <= a.visible_right && y >= a.visible_bottom && y <= a.visible_top;
}

// The bits of a pixel's value, which also counts for the largest one.
__device__ __forceinline__ uint32 counted(const RenderArguments &a, float value) {
    // Read as whole numbers, the bits of positive floats have the same order as the floats, so the
    // largest can be found with an atomic maximum (threads take turns). Most pixels aren't the
    // largest so far, and a plain look first spares them the wait. Which threads look when changes
    // from run to run, but not the result.
    const uint32 magnitude = __float_as_uint(fabsf(value));
    if (magnitude > *(volatile uint32 *)a.largest) atomicMax(a.largest, magnitude);
    return __float_as_uint(value);
}


// The value of one wave in a pixel: the mean of samples_per_pixel² samples [u] or [u²].
__device__ __forceinline__ float mean_in_pixel(const RenderArguments &a, const float *values, int column,
                                               int row) {
    const float samples = (float)a.samples_per_pixel;      // [-]
    const float last_x = (float)(a.cells_x - 1);           // [cells]
    const float last_y = (float)(a.cells_y - 1);           // [cells]
    float total = 0.0f;                                    // [u] or [u²]
    for (int sample_y = 0; sample_y < a.samples_per_pixel; ++sample_y) {
        const float offset_y = ((float)sample_y + 0.5f) / samples;  // [px]
        float y = a.grid_bottom + ((float)row + offset_y) * a.cells_per_pixel_y;  // [cells]
        y = clamped(clamped(y, a.visible_bottom, a.visible_top) - 0.5f, 0.0f, last_y);
        for (int sample_x = 0; sample_x < a.samples_per_pixel; ++sample_x) {
            const float offset_x = ((float)sample_x + 0.5f) / samples;  // [px]
            float x = a.grid_left + ((float)column + offset_x) * a.cells_per_pixel_x;  // [cells]
            x = clamped(clamped(x, a.visible_left, a.visible_right) - 0.5f, 0.0f, last_x);
            total += interpolated(values, a.cells_x, a.cells_y, x, y);
        }
    }
    return total * (1.0f / (samples * samples));
}

// One pixel per thread: the sum of what the waves have there.
extern "C" __global__ void render_values(RenderArguments a) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= a.width || row >= a.height) return;
    const float centre_x = a.grid_left + ((float)column + 0.5f) * a.cells_per_pixel_x;  // [cells]
    const float centre_y = a.grid_bottom + ((float)row + 0.5f) * a.cells_per_pixel_y;  // [cells]
    uint32 bits = OUTSIDE_THE_SCENE;
    if (in_the_visible_scene(a, centre_x, centre_y)) {
        float total = mean_in_pixel(a, a.values, column, row);  // [u] or [u²]
        for (int other = 0; other < a.other_count; ++other) {
            total += mean_in_pixel(a, a.other_values[other], column, row);
        }
        bits = counted(a, total);
    }
    a.image[row * a.width + column] = bits;
}


// One pixel per thread: the values of the one cell in which its centre lies. Cell (ix, iy) spans
// [ix, ix + 1] x [iy, iy + 1]. On the very Edge, rounding must not lead into the Sponge Layer.
extern "C" __global__ void render_raw_values(RenderArguments a) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= a.width || row >= a.height) return;
    const float x = a.grid_left + ((float)column + 0.5f) * a.cells_per_pixel_x;  // [cells]
    const float y = a.grid_bottom + ((float)row + 0.5f) * a.cells_per_pixel_y;  // [cells]
    uint32 bits = OUTSIDE_THE_SCENE;
    if (in_the_visible_scene(a, x, y)) {
        const int ix = min(max((int)floorf(x), a.first_visible_x), a.last_visible_x);
        const int iy = min(max((int)floorf(y), a.first_visible_y), a.last_visible_y);
        const size_t cell = (size_t)ix * a.cells_y + iy;
        float total = a.values[cell];                      // [u] or [u²]
        for (int other = 0; other < a.other_count; ++other) total += a.other_values[other][cell];
        bits = counted(a, total);
    }
    a.image[row * a.width + column] = bits;
}


// One pixel per thread: its value becomes a colour.
extern "C" __global__ void render_colours(RenderArguments a) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= a.width * a.height) return;
    float low = a.low, scale = a.scale;
    if (a.automatic_divisor > 0.0f) {
        const float high = __uint_as_float(*a.largest) / a.automatic_divisor;  // [u] or [u²]
        if (high >= SMALLEST_AUTOMATIC_RANGE) {            // otherwise the fallback, in low and scale
            low = a.low < 0.0f ? -high : a.low;            // symmetric, or starting at 0
            scale = 1.0f / (high - low);
        }
    }
    const uint32 bits = a.image[pixel];
    uint32 colour = 0;                                     // transparent
    if (bits != OUTSIDE_THE_SCENE) {
        const float scaled = clamped((__uint_as_float(bits) - low) * scale, 0.0f, 1.0f);  // [-]
        const int index = (int)(scaled * (float)(a.colormap_size - 1) + 0.5f);
        colour = a.colormap[min(max(index, 0), a.colormap_size - 1)];
    }
    a.image[pixel] = colour;
}


// ============================================
// DRAWING LIGHT OF SEVERAL COLOURS
// ============================================

// One wave's value in a pixel [u] or [u²]: that of the cell in which the pixel's centre lies (raw), or
// the mean of its samples.
template <bool raw>
__device__ __forceinline__ float value_in_pixel(const RenderArguments &a, const float *values, int column,
                                                int row, size_t cell) {
    return raw ? values[cell] : mean_in_pixel(a, values, column, row);
}

// The light in a pixel: the sum over the waves of colour x value. Troughs give no light.
template <bool raw>
__device__ __forceinline__ void add_up_light(const RenderArguments &a) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= a.width || row >= a.height) return;
    const float x = a.grid_left + ((float)column + 0.5f) * a.cells_per_pixel_x;  // [cells]
    const float y = a.grid_bottom + ((float)row + 0.5f) * a.cells_per_pixel_y;  // [cells]
    float *light = a.light + 3 * ((size_t)row * a.width + column);
    if (!in_the_visible_scene(a, x, y)) {
        light[0] = __uint_as_float(OUTSIDE_THE_SCENE);
        return;
    }
    const int ix = min(max((int)floorf(x), a.first_visible_x), a.last_visible_x);
    const int iy = min(max((int)floorf(y), a.first_visible_y), a.last_visible_y);
    const size_t cell = (size_t)ix * a.cells_y + iy;
    float red = 0.0f, green = 0.0f, blue = 0.0f;           // [u] or [u²]
    for (int wave = 0; wave <= a.other_count; ++wave) {
        const float *values = wave == 0 ? a.values : a.other_values[wave - 1];
        const float value = fmaxf(value_in_pixel<raw>(a, values, column, row, cell), 0.0f);
        red += a.wave_light[3 * wave] * value;
        green += a.wave_light[3 * wave + 1] * value;
        blue += a.wave_light[3 * wave + 2] * value;
    }
    counted(a, fmaxf(red, fmaxf(green, blue)));
    light[0] = red;
    light[1] = green;
    light[2] = blue;
}

// One pixel per thread
extern "C" __global__ void render_light(RenderArguments a) { add_up_light<false>(a); }
extern "C" __global__ void render_raw_light(RenderArguments a) { add_up_light<true>(a); }


// An amount of light, 0 to 1, as the byte that makes an sRGB screen emit it (IEC 61966-2-1).
__device__ __forceinline__ uint32 srgb_byte(float light) {
    const float encoded = light <= 0.0031308f ? 12.92f * light
                                              : 1.055f * powf(light, 1.0f / 2.4f) - 0.055f;  // [-]
    return (uint32)(255.0f * encoded + 0.5f);
}

// One pixel per thread: its light becomes a colour. The range starts at 0.
extern "C" __global__ void render_light_colours(RenderArguments a) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= a.width * a.height) return;
    float scale = a.scale;                                 // [1/u] or [1/u²]
    if (a.automatic_divisor > 0.0f) {
        const float high = __uint_as_float(*a.largest) / a.automatic_divisor;  // [u] or [u²]
        if (high >= SMALLEST_AUTOMATIC_RANGE) scale = 1.0f / high;
    }
    const float *light = a.light + 3 * (size_t)pixel;
    uint32 colour = 0;                                     // transparent
    if (__float_as_uint(light[0]) != OUTSIDE_THE_SCENE) {
        colour = 0xFF000000u;                              // opaque
        for (int channel = 0; channel < 3; ++channel) {
            colour |= srgb_byte(clamped(light[channel] * scale, 0.0f, 1.0f)) << (8 * channel);
        }
    }
    a.image[pixel] = colour;
}
