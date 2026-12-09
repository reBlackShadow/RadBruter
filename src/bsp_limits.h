#ifndef LM_BSP_LIMITS_H
#define LM_BSP_LIMITS_H

// BSP30 uses 32-bit byte offsets for texture and lighting data. These bounded
// storage capacities also cover maps exceeding the original QRAD 2 MiB arrays.
#define LM_BSP_MAX_TEXTURE_BYTES (64u * 1024u * 1024u)
#define LM_BSP_MAX_LIGHTING_BYTES (48u * 1024u * 1024u)
#define LM_BSP_MAX_LEAVES 32760

#endif
