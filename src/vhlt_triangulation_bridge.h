// CUDA constructs the numerical structures. This adapter copies source
// topology, owns native allocations and checks the explicit CPU reference.
#undef min
#undef max
#include "gpu_scene.h"
#include <cstring>
#include <stdexcept>
#if !defined(HLRAD_LOCALTRIANGULATION) || !defined(HLRAD_BILINEARINTERPOLATION) || !defined(HLRAD_FARPATCH_FIX)
#error Unsupported VHLT triangulation configuration
#endif
static_assert(PATCH_HUNT_OFFSET == .5 && DEFAULT_EDGE_WIDTH == .8 && ON_EPSILON == .04 && NORMAL_EPSILON == .00001);
static_assert(sizeof(localtriangulation_t::Wedge) == sizeof(LMNativeInterpWedge));
static_assert(sizeof(localtriangulation_t::HullPoint) == sizeof(LMNativeInterpHull));
void lm_native_export_vhlt_triangulations(LMVhltTrianBatch &batch) {
    auto &c=batch.config;c.faces=g_numfaces;c.patches=g_num_patches;c.enabled=g_lerp_enabled!=0;
#ifdef _WIN32
    c.windows_math=1;
#endif
    batch.faces.resize(c.faces);batch.patches.resize(c.patches);
    unsigned neighbor_capacity=0;
    for(unsigned f=0;f<c.faces;++f) {
        auto &out=batch.faces[f];const auto &face=g_dfaces[f];const auto *plane=getPlaneFromFace(&face);
        memcpy(out.smooth.normal,plane->normal,sizeof(vec3_t));out.distance=plane->dist;
        memcpy(out.smooth.center,g_face_centroids[f],sizeof(vec3_t));memcpy(out.smooth.offset,g_face_offset[f],sizeof(vec3_t));
        out.smooth.special=(g_texinfo[face.texinfo].flags&TEX_SPECIAL)!=0;
        out.smooth.first=unsigned(batch.edges.size());out.smooth.count=face.numedges;
        uint64_t possible=1;
        for(unsigned i=0;i<out.smooth.count;++i) {
            int index=g_dsurfedges[face.firstedge+i];const auto &edge=g_dedges[abs(index)];const auto &share=g_edgeshare[abs(index)];
            LMVhltTrianEdge value{};
            for(unsigned side=0;side<2;++side) {
                memcpy(value.vertices[side],g_dvertexes[edge.v[side]].point,sizeof(vec3_t));
                value.neighbor_first[side]=unsigned(batch.vertex_neighbors.size());
                for(const auto *entry=share.vertex_facelist[side];entry;entry=entry->next)batch.vertex_neighbors.push_back(unsigned(entry->face-g_dfaces));
                value.neighbor_count[side]=unsigned(batch.vertex_neighbors.size())-value.neighbor_first[side];
            }
            memcpy(value.smooth.start,value.vertices[index>0?0:1],sizeof(vec3_t));
            memcpy(value.smooth.end,value.vertices[index>0?1:0],sizeof(vec3_t));
            memcpy(value.smooth.normal,share.interface_normal,sizeof(vec3_t));
            memcpy(value.smooth.vertex_normal[0],share.vertex_normal[index>0?0:1],sizeof(vec3_t));
            memcpy(value.smooth.vertex_normal[1],share.vertex_normal[index>0?1:0],sizeof(vec3_t));
            value.smooth.smooth=share.smooth;value.smooth.coplanar=share.coplanar;
            const auto *other=share.faces[index>0?1:0];value.other=other?int(other-g_dfaces):-1;
            if(value.smooth.smooth)possible+=1+uint64_t(value.neighbor_count[0])+value.neighbor_count[1];
            batch.edges.push_back(value);
        }
        out.neighbor_first=neighbor_capacity;out.neighbor_capacity=unsigned(std::min<uint64_t>(c.faces,possible));
        if(uint64_t(neighbor_capacity)+out.neighbor_capacity>UINT32_MAX)throw std::runtime_error("VHLT neighbor capacity overflow");
        neighbor_capacity+=out.neighbor_capacity;
        out.patch_first=unsigned(batch.indices.size());
        for(const auto *patch=g_face_patches[f];patch;patch=patch->next)batch.indices.push_back(unsigned(patch-g_patches));
        out.patch_count=unsigned(batch.indices.size())-out.patch_first;
    }
    for(unsigned i=0;i<c.patches;++i) {
        const auto &patch=g_patches[i];auto &out=batch.patches[i];
        memcpy(out.origin,patch.origin,sizeof(vec3_t));out.face=patch.faceNumber;
        out.first=unsigned(batch.vertices.size()/3);out.count=patch.winding->m_NumPoints;
        for(unsigned p=0;p<out.count;++p)batch.vertices.insert(batch.vertices.end(),patch.winding->m_Points[p],patch.winding->m_Points[p]+3);
    }
    c.edges=unsigned(batch.edges.size());c.indices=unsigned(batch.indices.size());
    c.vertex_neighbors=unsigned(batch.vertex_neighbors.size());c.vertices=unsigned(batch.vertices.size()/3);
}
void lm_native_accept_vhlt_triangulations(const LMVhltTrianBatch &batch,bool audit) {
    if(batch.face_results.size()!=unsigned(g_numfaces)||batch.locals.size()!=unsigned(g_num_patches))
        throw std::runtime_error("Invalid VHLT CUDA triangulation result count");
    if(audit)for(int f=0;f<g_numfaces;++f)CreateTriangulations(f);
    for(unsigned f=0;f<unsigned(g_numfaces);++f) {
        const auto &face=batch.faces[f];const auto &result=batch.face_results[f];
        auto *native=audit?g_facetriangulations[f]:new facetriangulation_t;
        if(audit) {
            if(native->neighbors.size()!=result.neighbor_count||native->walls.size()!=result.wall_count||
               native->usedpatches.size()!=result.used_count||native->localtriangulations.size()!=face.patch_count)
                Error("VHLT CUDA triangulation counts differ on face %u",f);
            for(unsigned i=0;i<result.neighbor_count;++i)if(unsigned(native->neighbors[i])!=batch.neighbors[result.neighbor_first+i])
                Error("VHLT CUDA triangulation neighbor order differs on face %u",f);
            for(unsigned i=0;i<result.used_count;++i)if(unsigned(native->usedpatches[i])!=batch.used[result.used_first+i])
                Error("VHLT CUDA triangulation used-patch order differs on face %u",f);
            for(unsigned i=0;i<result.wall_count;++i) {
                const auto &a=native->walls[i];const auto &b=batch.walls[result.wall_first+i];
                if(memcmp(a.points,b.points,sizeof a.points)||memcmp(a.direction,b.direction,sizeof a.direction)||memcmp(a.normal,b.normal,sizeof a.normal))
                    Error("VHLT CUDA triangulation wall differs on face %u, wall %u",f,i);
            }
        }else{
            native->facenum=f;
            for(unsigned i=0;i<result.neighbor_count;++i)native->neighbors.push_back(batch.neighbors[result.neighbor_first+i]);
            for(unsigned i=0;i<result.used_count;++i)native->usedpatches.push_back(batch.used[result.used_first+i]);
            for(unsigned i=0;i<result.wall_count;++i) {
                facetriangulation_t::Wall wall;const auto &in=batch.walls[result.wall_first+i];
                memcpy(wall.points,in.points,sizeof wall.points);memcpy(wall.direction,in.direction,sizeof wall.direction);memcpy(wall.normal,in.normal,sizeof wall.normal);
                native->walls.push_back(wall);
            }
            g_facetriangulations[f]=native;
        }
        for(unsigned p=0;p<face.patch_count;++p) {
            unsigned id=batch.indices[face.patch_first+p];const auto &out=batch.locals.at(id);
            auto *local=audit?native->localtriangulations[p]:new localtriangulation_t;
            if(audit) {
                if(local->patchnum!=out.patchnum||memcmp(local->plane.normal,out.plane_normal,sizeof(vec3_t))||
                   memcmp(&local->plane.dist,&out.plane_distance,sizeof(float))||memcmp(local->center,out.center,sizeof(vec3_t))||
                   memcmp(local->normal,out.normal,sizeof(vec3_t))||local->neighborfaces.size()!=out.neighbor_count||
                   local->sortedwedges.size()!=out.wedge_count||local->sortedhullpoints.size()!=out.hull_count||
                   unsigned(local->winding.m_NumPoints)!=out.vertex_count)
                    Error("VHLT CUDA local triangulation differs on face %u, patch %u",f,id);
                for(unsigned i=0;i<out.neighbor_count;++i)if(unsigned(local->neighborfaces[i])!=batch.neighbors[out.neighbors+i])
                    Error("VHLT CUDA local neighbor order differs on patch %u",id);
                for(unsigned i=0;i<out.wedge_count;++i)if(memcmp(&local->sortedwedges[i],&batch.wedges[out.wedges+i],sizeof(LMNativeInterpWedge)))
                    Error("VHLT CUDA local wedge differs on patch %u, wedge %u",id,i);
                for(unsigned i=0;i<out.hull_count;++i)if(memcmp(&local->sortedhullpoints[i],&batch.hulls[out.hulls+i],sizeof(LMNativeInterpHull)))
                    Error("VHLT CUDA local hull differs on patch %u, hull %u",id,i);
                for(unsigned i=0;i<out.vertex_count;++i)if(memcmp(local->winding.m_Points[i],batch.vertices.data()+size_t(out.vertices+i)*3,sizeof(vec3_t)))
                    Error("VHLT CUDA local winding differs on patch %u",id);
            }else{
                local->plane=*getPlaneFromFaceNumber(f);memcpy(local->plane.normal,out.plane_normal,sizeof(vec3_t));local->plane.dist=out.plane_distance;
                local->winding=*g_patches[id].winding;memcpy(local->center,out.center,sizeof(vec3_t));memcpy(local->normal,out.normal,sizeof(vec3_t));local->patchnum=out.patchnum;
                for(unsigned i=0;i<out.neighbor_count;++i)local->neighborfaces.push_back(batch.neighbors[out.neighbors+i]);
                local->sortedwedges.resize(out.wedge_count);local->sortedhullpoints.resize(out.hull_count);
                if(out.wedge_count)memcpy(local->sortedwedges.data(),batch.wedges.data()+out.wedges,size_t(out.wedge_count)*sizeof(LMNativeInterpWedge));
                if(out.hull_count)memcpy(local->sortedhullpoints.data(),batch.hulls.data()+out.hulls,size_t(out.hull_count)*sizeof(LMNativeInterpHull));
                native->localtriangulations.push_back(local);
            }
        }
    }
}
