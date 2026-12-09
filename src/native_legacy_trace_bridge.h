#undef min
#undef max
#include "gpu_scene.h"
void lm_native_export_shadow_scene(LMNativeShadowScene &scene) {
    static_assert(sizeof(tnode_t) == sizeof(LMTraceNode));
    scene.nodes.resize(g_numnodes);
    memcpy(scene.nodes.data(), tnodes, size_t(g_numnodes) * sizeof(tnode_t));
}
