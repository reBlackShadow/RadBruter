# Changelog

## v0.3.0

Windows x64 build from November 3, 2026. Changes since v0.2.0.

### Recovery

- QRAD and ZHLT now estimate map-specific compiler settings before recovering texture lights. Use `--qrad-settings` or `--zhlt-settings` to supply the options explicitly.
- QRAD detects gamma and maps without bounced light, improving recovery on the Xen maps.
- ZHLT handles sparse visibility matrices on large maps, zero-area patches, and differences in switchable-light styles.
- Use `--evaluate-rad` to bake an existing RAD file and measure its agreement with the original BSP lightmaps.

### Acceleration

- CUDA accelerates QRAD and ZHLT geometry, direct lighting, transfers, full bounce loops, interpolation, and lightmap encoding. Fitting and recipe scoring also use the GPU where available.
- QRAD and ZHLT can use their AVX2 engines when CUDA is unavailable. RadBruter checks hardware support before loading optimized code and falls back to scalar CPU execution.

### Compatibility

- Accepts the swapped lump order used by original Blue Shift BSPs and larger entity sections in Day of Defeat maps.
- Searches installed mod and base-game folders for WADs. Use `--waddir` to set search priority explicitly.
