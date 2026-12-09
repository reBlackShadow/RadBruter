![RadBruter](Banner.png)

# RadBruter

Recover RAD texture-light values from compiled **GoldSrc BSP30** maps on Windows and Linux.
RadBruter scans BSP fingerprints to choose a compiler, detects CUDA or CPU processing, and chooses
the thread count automatically. CUDA bounce loops and lightmap encoding are available for QRAD, ZHLT, VHLT and SDHLT,
with automatic CPU fallback when CUDA is unavailable.
CUDA initialization, compilation, allocation and execution failures stop the recovery and report the error.
QRAD and ZHLT have guarded AVX2 builds of their complete numerical engines.
All four compilers also have vectorized bounce gathering. CPU features and the operating
system's XMM/YMM state support are checked before loading the optimized modules;
the original CPU path remains available without setup.
Automatic acceleration priority is **CUDA → AVX2 → scalar CPU** for all four compilers.
The existing progress line identifies the selected accelerator as CUDA, AVX2 or CPU.
The QRAD/ZHLT source runs geometry, direct lighting, transfers, complete bounce loops,
interpolation and encoding on CUDA. Recovery fitting, robust initialization, derivatives,
accuracy reductions, recipe scoring and consensus calculations also have CUDA paths.
Host work includes file parsing, candidate selection, allocation and transport.
Windows x64 acceptance and the installed Release build are recorded in
QRAD/ZHLT completion. VHLT/SDHLT still have remaining CUDA
stages; see the compiler coverage.

The latest QRAD/ZHLT speed work keeps consensus models
in VRAM and reuses CUDA accuracy results within each candidate comparison.
Complete recovery comparisons retain identical RAD output and validation metrics.

Deeper fitting work adds ordered CUDA graph batches,
exact GPU row memoization and separate fitting kernels that eliminate local
working arrays. Pascal compilation and complete recovery comparisons pass;
physical GTX 1080 Ti timings remain unmeasured.

## Download

The [Windows x64 build](build/Release) is included in the repository.
Clone the repository or download and extract its ZIP, then run `build/Release/radbruter.exe`.
Keep `radbruter.exe` beside the `bin` folder.

See the [changelog](CHANGELOG.md) for changes since v0.2.0.
`bin` contains the compiler workers, guarded AVX2 engine modules and NVRTC runtime libraries.

## Usage

```bat
radbruter.exe map.bsp
radbruter.exe map -qrad -v
```

On Linux, use `./radbruter`. The `.bsp` extension is optional.

Original Blue Shift BSP30 maps are accepted automatically, including their swapped
entity/plane directory. Day of Defeat maps with larger entity sections are supported
up to 512 KiB and 2,048 entities. Compiler input is normalized in a private copy;
the original BSP remains unchanged. Source-engine maps such as Day of Defeat: Source
use a different format and are not supported.

Recovery starts immediately with one automatic accuracy-refinement pipeline.
It retains byte-level refinement and uncached validation, and stops repeated passes when the fit stops changing.
Live progress shows the map, compiler, completed work and an estimated remaining time.
The result is saved to `output/<map>.rad` with whole-number values. The input BSP is unchanged.

| Option | Purpose |
| --- | --- |
| `-o FILE` | Choose the output RAD file. |
| `--waddir DIR` | Search a WAD directory or a game root and its mod folders. |
| `-qrad`, `-zhlt`, `-vhlt`, `-sdhlt` | Force a compiler instead of automatic selection. |
| `--qrad-settings "OPTIONS"` | Use these original QRAD options, such as `"-extra -scale 1.1"` or `"defaults"`, instead of matching them to the map. |
| `--zhlt-settings "OPTIONS"` | Use these original ZHLT hlrad options, such as `"-extra -bounce 16 -smooth 80"` or `"defaults"`, instead of matching them to the map. |
| `--evaluate-rad FILE` | Bake an existing RAD (with `--qrad-settings` or `--zhlt-settings`) and report how closely it reproduces the map's lightmaps. |
| `--skip-lows` | Omit texture lights with emission below 1000. |
| `--threads N` | Set the thread limit. |
| `--backend auto\|cpu\|cuda` | Choose the processing backend. |
| `--profile FILE` | Save phase timings, CUDA counters and optimizer stall reasons as JSON. |
| `-v`, `--verbose` | Show detailed diagnostics. |
| `-h`, `--help` | Show help. |

WADs beside the map, beside `radbruter.exe`, or in the current directory are
found automatically; no WAD option is needed when all required files are there.
You can also supply a game root or a mod folder. A game root searches its immediate
mod folders, and a mod folder also searches the sibling `valve` directory.
For maps installed in `<mod>/maps`, the mod and base-game folders are automatic.
These commands accept the same game installation:

```bat
radbruter an_house --waddir "D:\Half-Life Vanilla"
radbruter an_house --waddir D:\Half-Life Vanilla
radbruter an_house --waddir "D:\Half-Life Vanilla\cstrike"
radbruter an_house --waddir D:\Half-Life Vanilla\cstrike
```

Unquoted `--waddir` words are joined to the longest existing directory before
the next option. Quotes are still needed for shell characters such as `&`.
Repeated `--waddir` directories take priority in their listed order, followed by
the map, executable and current directories, then discovered game folders.
Game-root discovery checks `valve` first, then other mod folders in sorted order;
it does not recursively scan the whole drive. Use `-v` to see the search paths.

Compiler detection is automatic and scans stored BSP patterns: lightmap layout, generated
texture names and compiler/RAD metadata. It performs no lighting bakes. Missing, conflicting
or ambiguous fingerprints fall back to QRAD. Use a compiler flag when you know the original
toolchain. Normal output stays quiet; `-v` shows the evidence. See the
fingerprint rules for their scope and limitations.

QRAD maps were not all compiled with the same options. `c1a0e` used no `-extra`
with `-scale 1.1`, `c0a0` used `-chop 256 -maxchop 256`, the Xen map `c4a1`
used `-extra -scale 1.8 -bounce 0 -gamma 0.6`, and most other retail maps used
`-extra` at the default scale. Before fitting, QRAD recovery measures `-gamma`
from the colour ratios within lightmap samples. It then matches `-extra`,
`-chop`/`-maxchop`, `-scale` and `-bounce` to the BSP's lightmaps, refits under
the match, and refines the scale together with the texture lights. It prints
the result in QRAD syntax, for example `QRAD settings: -chop 256 -maxchop 256`.
Pass that text to `--qrad-settings` to skip matching or to check a RAD with
`--evaluate-rad`.

On eleven retail maps, exact lightmap-byte agreement rises from a median of 69%
to 95%, and total recovery time falls 12%. `c0a0` goes from 30% to 94% exact in
13 instead of 26 seconds. The Xen maps `c4a1` and `c4a2`, both compiled with
`-gamma 0.6`, go from 24.5% to 99.8% and from 30.8% to 94.2% exact. See the
settings report.

ZHLT maps differ too. The previous fixed worker command, `-extra` with hlrad's
defaults, matched `cs_italy`, but the other maps differ:

- `cs_siege` was compiled with `-bounce 16 -smooth 80`;
- `de_piranesi` with `-scale 1.7`;
- `de_cbble` with `-gamma 0.35 -sky 0.5`, and Day of Defeat's `dod_charlie`
  with `-gamma 0.62`;
- `de_dust` and `de_dust2` without `-extra`;
- Blue Shift's `ba_canal1` with `-nodynbounce`.

Before fitting, ZHLT recovery bakes the entity lights alone under candidate
settings. It scores each at its own best light scale and gamma, and keeps the
settings that reproduce the most lightmap bytes where texture lights do not
reach. Lightmaps are linear in hlrad's sky strength, so one extra bake scores
every strength. Maps beyond hlrad's 65,535-patch visibility matrix are baked
with `-sparse`. The settings are printed in hlrad syntax, for example
`ZHLT settings: -extra -bounce 16 -smooth 80`; pass that text to
`--zhlt-settings` to skip matching.

All 16 tested ZHLT maps now recover; 9 used to stop with an error. `cs_siege`
goes from 23% to 84% exact bytes and `de_vegas` from 15% to 65%. `de_cbble`,
`de_piranesi`, `dod_avalanche` and `dod_charlie` now reach 81%, 92%, 83% and
83%. Maps whose
settings were already right keep their RAD output and take 3-9 seconds
longer. On the seven maps that recovered before, total time rises 8%. See the
ZHLT settings report.

QRAD recovery preserves the BSP's existing lightmap grids and animated-light style slots.
Lighting values are recalculated; differences in style discovery no longer reject an otherwise
compatible map. The input BSP remains unchanged.

QRAD now reuses compatible visibility, sampling geometry and interpolation plans, uses bounded
GPU workspaces, and validates fewer derivative probes. On an RTX 5090 with eight CPU threads,
complete `c1a0e` recovery falls from 181.5 to 40.9 seconds, and `c0a0` from 190.8 to 91.1 seconds.
Per-bake sampling, bounce settings and uncached final validation are retained. The fitted RAD
can differ slightly; MAE improves on both measured maps, with small mixed changes in the other
accuracy metrics. Pascal compilation and substantially lower memory use are verified; these
timings are not GTX 1080 Ti measurements. See the QRAD performance report.

Further QRAD work adds GPU fitting, earlier reuse of resident tables/plans,
packed visibility entries, smaller encoding replies, texture sample indexing
and less CPU copying, hashing and output overhead.
See the earlier candidate report.
The latest QRAD revision reduces full c0a0 recovery
from 45.5 to 40.6 seconds on the same RTX 5090 with eight CPU threads, fresh
recovery caches and identical RAD output. It reduces inactive-style storage
and transport, avoids redundant transfer uploads, builds bounded visibility
lists and reuses direct results when the complete lighting inputs match.

BSP input supports up to 64 MiB of texture data, 48 MiB of lighting and 32,760
leaves. QRAD uses the same expanded byte/leaf storage, while retaining its
65,536-patch limit. ZHLT retains its 8,192-leaf limit. Native texture and lighting
buffers grow to fit accepted input without lowering their compiler defaults.
Maps exceeding QRAD's patch capacity need an explicit `-vhlt` or `-sdhlt` choice;
an unknown compiler still falls back to QRAD.

Use `radbruter.exe map.bsp --skip-lows` to leave faint recovered emitters out of the RAD.
The cutoff uses the strongest RGB emission channel, including any brightness multiplier;
1000 is kept. It applies to all compilers on CPU and CUDA. Low estimates are removed after
compiler selection, before further refinement, and checked again after rounding.
This also omits real texture lights below the cutoff. Without the flag, recovery is unchanged.

## Build

The commands below use the full development checkout.

The first build needs internet access to restore dependencies automatically.

### Windows

Install **Visual Studio 2022 or newer**, the **Desktop development with C++** workload and a Windows SDK.
Open `RadBruter.sln`, select **Release | x64**, and build. CMake and the CUDA Toolkit are not required.

Or use a Visual Studio Developer terminal:

```bat
msbuild RadBruter.sln /m /p:Configuration=Release /p:Platform=x64
```

### Linux

Install GCC, **CMake 3.24+**, Ninja and OpenSSL development headers, then run:

```sh
cmake --preset release
cmake --build --preset release
```

Output: `build/Release/radbruter.exe` on Windows or `build/Release/radbruter` on Linux.
Use Release for normal recovery; Debug is much slower.

Compiler selection and recovered values are estimates, not proof of the original compiler or RAD file.
See compiler details.

## Native CUDA batches and diagnostics

VHLT and SDHLT use up to 4,096 active face tasks. The pool is bounded by
the face count and one quarter of currently available RAM, including each task's
2 MiB stack reservation and the compiler's face buffers. Allocation failure reduces
the pool before face work begins. Sampling, bounces, light order and per-face
accumulation remain unchanged. `--threads` controls CPU concurrency independently.
Each batch evaluates one (sample, light) pair per CUDA thread and then adds the pairs
per sample in the compiler's light order, so texture lights with thousands of patches
no longer serialize inside one thread per sample; the sums are the same values in the
same order as the CPU compiler. Device buffers synchronize per buffer rather than per
call, so a batch round trip costs two stream synchronizations.
ZHLT prepares independent sample positions in parallel on CUDA and submits up to
65,536 light queries per batch. Its decoded PVS table is uploaded once per session.
CUDA performs ordered face-style admission, sample weighting and patch feedback;
scenes exceeding the usual style workspace use an ordered CUDA face batch.
Bounce-style propagation preserves the original patch order while a GPU warp
finds each candidate style's first occurrence in parallel. Sampling, light order
and floating-point accumulation remain identical to the CPU reference.
Each recovery admits one complete native CUDA bake at a time through a cancellable
FIFO queue. The progress line shows the active phase and active/queued bake counts.
`-v` and `--profile` include faces, queries, batches, capacity and GPU connection wait
time; profiles also record time spent waiting for bake admission.
Native profiles separate sampling, light evaluation, face processing, interpolation
and bouncing, with GPU-service durations that include device transfers. Measured
ZHLT improvements and validation are recorded in the
throughput report.
ZHLT reuses geometry and sampling results only when their input dependencies match,
and reuses resident CUDA transfer tables before loading disk copies. Derivative
models require matching structure and agreement with the current baked response.
The earlier ZHLT work reduced `cs_siege` recovery from 9m19s to about 4m10s,
with bakes falling from 404 to 177; see the recovery report.
The previous ZHLT work brought the complete run to **57-59 seconds**, including
all three refinement passes, rounding and uncached validation, on the same RTX 5090.
It avoids redundant full bakes for weak emission changes, reuses query preparation,
and keeps large fitting objectives on the GPU. Sampling and bounce settings are
unchanged. See the one-minute recovery report for
timings, accuracy differences and older-GPU limits; the earlier CPU fitting
improvement is recorded in the fitting report.
The latest ZHLT follow-up measures **52.6-55.2 seconds**
against a 61.2-second baseline in the current session, with identical RAD output.
It removes redundant result transfers and hands freshly built transfer tables
directly to bouncing. Peak worker RAM falls from 6.3 GB to about 1.7 GB.
`--profile FILE` also writes `FILE.bakes.jsonl` as probes finish, including each
bake's phase timings, cache hits and RAD inputs. This journal remains available
when a run is cancelled or fails before its final profile is written.

Basis probes for QRAD and ZHLT bake every named texture at a tiny background emission
(0.01) alongside the probed texture. Both compilers chop any emitting face finely but
only cast direct light from 25 upward, so all basis probes share one patch layout and
transfer table without adding surface lights; the measured slope is the same basis column.
VHLT and SDHLT tie their chop to the casting decision and keep separate probes. If a
shared layout exceeds a compiler's patch limit, recovery falls back to separate probes.

Workers inherit only these `LM_*` diagnostic variables from the launching shell:

| Variables | Purpose |
| --- | --- |
| `LM_DISABLE_AVX2`, `LM_DISABLE_PREP_PARALLEL` | Exercise the existing scalar and serial CPU paths. |
| `LM_AUDIT_VHLT_FILTER`, `LM_AUDIT_VHLT_FEEDBACK` | Compare CUDA sample filtering and area-weighted patch feedback with VHLT's original calculations. |
| `LM_AUDIT_VHLT_PATCHES` | Compare CUDA patch geometry, subdivision, origin hunting and material metadata with VHLT's original constructors. |
| `LM_AUDIT_VHLT_FINISH` | Compare CUDA ambient/emissive additions, face/patch style selection and discarded-light diagnostics with VHLT's original calculations. |
| `LM_AUDIT_VHLT_COMPOSE` | Compare CUDA translucent cache and additive patch-light composition with VHLT's original loops. |
| `LM_AUDIT_VHLT_SAMPLES` | Compare CUDA texture bases, extents, blur dimensions and cache coordinates with VHLT's original routines. |
| `LM_AUDIT_VHLT_SMOOTHING` | Compare CUDA edge pairing, smoothing matrices, vertex normals and ordered neighboring faces with VHLT's original construction. |
| `LM_AUDIT_VHLT_NORMALS` | Compare CUDA lighting normals and translucent reverse normals with VHLT's original calculations. |
| `LM_AUDIT_VHLT_LAYOUT` | Compare CUDA final style selection, sample binding, lightmap offsets and discarded-light diagnostics with VHLT's original routine. |
| `LM_AUDIT_VHLT_PVS` | Compare CUDA visibility rows and BSP leaf classification with VHLT's original routines. |
| `LM_AUDIT_VHLT_TRIANGULATIONS` | Compare CUDA neighbors, walls, local wedges/hulls and used-patch ordering with VHLT's original construction. |
| `LM_AUDIT_CPU_GATHER`, `LM_AUDIT_GPU_GATHER` | Compare accelerated bounce gathering with the compiler reference. |
| `LM_AUDIT_GPU_DIRECT`, `LM_AUDIT_GPU_TRACE`, `LM_AUDIT_GPU_INDIRECT` | Audit QRAD device stages. |
| `LM_AUDIT_VISIBILITY_CACHE`, `LM_AUDIT_NATIVE_TRANSFERS` | Audit visibility reuse and native transfers. |
| `LM_AUDIT_NATIVE_TRACE`, `LM_AUDIT_NATIVE_DIRECT`, `LM_AUDIT_NATIVE_INTERPOLATION` | Audit native tracing, direct queries and interpolation. |
| `LM_AUDIT_NATIVE_SKY`, `LM_AUDIT_NATIVE_COPYLIGHT`, `LM_AUDIT_NATIVE_LIGHTS`, `LM_AUDIT_NATIVE_REFLECTIVITY` | Audit native setup stages. |
| `LM_AUDIT_ZHLT_GEOMETRY`, `LM_AUDIT_ZHLT_SAMPLES` | Audit ZHLT geometry and sampling. |
| `LM_AUDIT_ZHLT_DIRECT_TRANSPORT` | Exercise the full ZHLT query-result roundtrip when auditing stage handoffs. |
| `LM_AUDIT_ZHLT_BASIS` | Use separate initialization probes when auditing RGB basis packing. |
| `LM_AUDIT_QRAD_GEOMETRY`, `LM_AUDIT_QRAD_SAMPLES`, `LM_AUDIT_QRAD_LIGHTS`, `LM_AUDIT_QRAD_PLANS` | Audit QRAD setup and interpolation plans. |

Presence enables these diagnostics, including a value of `0`. Other inherited
`LM_*` variables are filtered; worker descriptors, cache paths and backend settings
are supplied privately by the parent. Audits are opt-in and can be slow.

Both builds embed CUDA sources in the order recorded in the source manifest.
Missing, duplicate and unlisted kernel headers fail the build. For an isolated
build, set the MSBuild `BuildRoot` property (with a trailing `/`), or configure CMake
in a fresh directory with `-DRB_OUTPUT_DIR=<absolute-output-directory>`.
Dependencies and compiler workers remain beside the executable in `bin`.

The throughput audit records the release checks
and distinguishes measured results from work still awaiting validation.

## Development history

Historical builds, source snapshots, scripts and validation records are stored in
the project history archive, with their
original project-relative paths. Older work reports refer to those archived paths.
The cleanup manifest records preserved hashes
and discarded build intermediates and caches. The current runtime remains in `build/Release`.
