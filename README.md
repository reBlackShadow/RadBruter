![RadBruter banner](Banner.png)

<h1 align="center">RadBruter</h1>

<p align="center">Recover <code>.rad</code> texture-light values from compiled <strong>GoldSrc BSP30</strong> maps.</p>

<p align="center">
  <a href="https://github.com/reBlackShadow/RadBruter/releases/latest/download/RadBruter-Windows-x64.zip"><strong>Download for Windows x64</strong></a>
  &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
  &nbsp;·&nbsp;
  <a href="src/">Source</a>
</p>

## Quick start

Extract the release ZIP and open the folder containing `radbruter.exe` in PowerShell. Keep the `bin` folder beside the executable.

```powershell
.\radbruter.exe "D:\Half-Life\valve\maps\c0a0.bsp"
```

RadBruter chooses a compiler, acceleration backend, and thread count automatically. The progress line shows the active stage and estimated time remaining. The recovered values are written to `output\c0a0.rad` as whole numbers.

| Maps | Compilers | Acceleration |
| --- | --- | --- |
| GoldSrc BSP30, including original Blue Shift and Day of Defeat maps | QRAD, ZHLT, VHLT, SDHLT | CUDA → AVX2 → scalar CPU |

## Common options

| Option | What it does |
| --- | --- |
| `-o FILE` | Save the RAD file to a different location |
| `--waddir DIR` | Check a WAD folder, game root, or mod folder |
| `-qrad`, `-zhlt`, `-vhlt`, `-sdhlt` | Select a compiler explicitly |
| `--backend auto\|cpu\|cuda` | Select the processing backend |
| `--skip-lows` | Omit emitters whose strongest channel is below 1000 |
| `--threads N` | Limit CPU threads |
| `-v` / `--help` | Show diagnostic output or list the available options |

## Reference

<details>
<summary><strong>Map detection and WAD search</strong></summary>

RadBruter identifies the compiler from lightmap layout, generated texture names, and any compiler or RAD metadata in the BSP. Ambiguous matches fall back to QRAD. Run with `-v` to see the evidence and WAD search paths.

- WADs are discovered beside the map, beside the executable, and in the working directory. For an installed map under `<mod>\maps`, RadBruter also checks the mod folder and the base game's `valve` folder.
- Repeat `--waddir` to check multiple paths in order before automatic discovery. A game root checks `valve` first, then its immediate mod folders.
- Original Blue Shift BSP30 files use a swapped entity and plane directory. RadBruter normalizes the compiler's working copy of the map.
- BSP input accepts up to 64 MiB of texture data, 48 MiB of lighting data, and 32,760 leaves. Day of Defeat entity sections can use up to 512 KiB and 2,048 entities. QRAD retains its 65,536-patch limit, and ZHLT retains its 8,192-leaf limit. Select VHLT or SDHLT explicitly for maps that exceed QRAD's patch capacity.

```powershell
.\radbruter.exe an_house --waddir "D:\Half-Life\cstrike"
```

</details>

<details>
<summary><strong>QRAD and ZHLT settings</strong></summary>

RadBruter estimates the map's compiler options before fitting texture-light values. It prints the selected settings in the original compiler syntax.

| Compiler | Settings matched |
| --- | --- |
| **QRAD** | Extra sampling, patch size, light scale, bounce count, and gamma |
| **ZHLT** | Extra sampling, bounce count, smoothing, dynamic bounce, sky strength, light scale, and gamma. Large layouts can use `-sparse`. |

Pass the printed options back with `--qrad-settings` or `--zhlt-settings` to reuse them. Both options also accept `"defaults"`. Use `--evaluate-rad` to bake an existing RAD and compare the result with the original BSP lightmaps.

```powershell
.\radbruter.exe c0a0 -qrad --qrad-settings "-chop 256 -maxchop 256"
.\radbruter.exe cs_siege -zhlt --zhlt-settings "-extra -bounce 16 -smooth 80" --evaluate-rad .\lights.rad
```

The fitted values and matched settings are estimates. Exact compiler options can differ between maps from the same game. For example, the Xen maps `c4a1` and `c4a2` match `-gamma 0.6`, while `de_dust` and `de_dust2` match ZHLT without `-extra`.

</details>

<details>
<summary><strong>Validation and performance</strong></summary>

| Local test | Before settings matching | After settings matching |
| --- | ---: | ---: |
| QRAD median exact lightmap bytes across 11 retail maps | 69% | 95% |
| QRAD exact bytes on `c4a1` | 24.5% | 99.8% |
| ZHLT recoveries completed across 16 maps | 7 | 16 |
| ZHLT exact bytes on `cs_siege` | 23% | 84% |

In the QRAD settings comparison, total recovery time dropped 12% on the same RTX 5090 and Ryzen 9 9950X3D. Across the seven ZHLT maps that already ran, settings matching added 8% to total time. Those figures describe the tested maps and hardware.

QRAD and ZHLT accelerate geometry, direct lighting, transfers, bounces, interpolation, and encoding on CUDA. Fitting and recipe scoring can also run on the GPU. VHLT and SDHLT accelerate bounce gathering and lightmap encoding, with CUDA batches for stages such as sampling and light evaluation.

</details>

<details>
<summary><strong>Profiling and diagnostics</strong></summary>

Use `--profile FILE` to save timings, CUDA counters, and optimizer stall reasons as JSON. RadBruter writes each finished probe to `FILE.bakes.jsonl`, including timing, cache hits, and RAD inputs. Both the progress line and profiles report native CUDA bake activity. A selected CUDA backend reports initialization or execution failures directly.

| Environment variables | Purpose |
| --- | --- |
| `LM_DISABLE_AVX2`, `LM_DISABLE_PREP_PARALLEL` | Test scalar CPU and serial preparation paths |
| `LM_AUDIT_CPU_GATHER`, `LM_AUDIT_GPU_GATHER` | Audit accelerated bounce gathering |
| `LM_AUDIT_GPU_DIRECT`, `LM_AUDIT_GPU_TRACE`, `LM_AUDIT_GPU_INDIRECT` | Audit QRAD device stages |
| `LM_AUDIT_VISIBILITY_CACHE`, `LM_AUDIT_NATIVE_TRANSFERS` | Audit visibility and transfer reuse |
| `LM_AUDIT_NATIVE_TRACE`, `LM_AUDIT_NATIVE_DIRECT`, `LM_AUDIT_NATIVE_INTERPOLATION` | Audit native tracing, direct queries, and interpolation |
| `LM_AUDIT_NATIVE_SKY`, `LM_AUDIT_NATIVE_COPYLIGHT`, `LM_AUDIT_NATIVE_LIGHTS`, `LM_AUDIT_NATIVE_REFLECTIVITY` | Audit native setup stages |
| `LM_AUDIT_QRAD_GEOMETRY`, `LM_AUDIT_QRAD_SAMPLES`, `LM_AUDIT_QRAD_LIGHTS`, `LM_AUDIT_QRAD_PLANS` | Audit QRAD setup and interpolation plans |
| `LM_AUDIT_ZHLT_GEOMETRY`, `LM_AUDIT_ZHLT_SAMPLES`, `LM_AUDIT_ZHLT_DIRECT_TRANSPORT`, `LM_AUDIT_ZHLT_BASIS` | Audit ZHLT geometry, sampling, transport, and basis probes |
| `LM_AUDIT_VHLT_FILTER`, `LM_AUDIT_VHLT_FEEDBACK`, `LM_AUDIT_VHLT_PATCHES`, `LM_AUDIT_VHLT_FINISH`, `LM_AUDIT_VHLT_COMPOSE` | Audit VHLT filtering, feedback, patches, finishing, and composition |
| `LM_AUDIT_VHLT_SAMPLES`, `LM_AUDIT_VHLT_SMOOTHING`, `LM_AUDIT_VHLT_NORMALS`, `LM_AUDIT_VHLT_LAYOUT`, `LM_AUDIT_VHLT_PVS`, `LM_AUDIT_VHLT_TRIANGULATIONS` | Audit VHLT samples, smoothing, normals, layout, visibility, and triangulation |

Setting an audit variable enables it even when its value is `0`. Audits can increase run time.

</details>

<details>
<summary><strong>Build from a full development checkout</strong></summary>

This repository provides the source snapshot and the prebuilt Windows x64 bundle. Use the full development checkout with its build files for the commands below. The first build restores dependencies from the internet.

**Windows**

Install Visual Studio 2022 or newer with the Desktop development with C++ workload and a Windows SDK. Open `RadBruter.sln` and select **Release | x64**, or run this from a Visual Studio Developer terminal.

```powershell
msbuild RadBruter.sln /m /p:Configuration=Release /p:Platform=x64
```

**Linux**

Install GCC, CMake 3.24+, Ninja, and the OpenSSL development headers.

```sh
cmake --preset release
cmake --build --preset release
```

The build produces `build/Release/radbruter.exe` on Windows or `build/Release/radbruter` on Linux. On Linux, invoke it as `./radbruter`.

</details>
