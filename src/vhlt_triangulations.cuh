// VL34 local-triangulation construction. Transport contains original topology;
// neighbors, walls, wedge pruning, squares and hulls are calculated on CUDA.
namespace vhlt_trian {
__device__ void copy(const float *a, float *b) { for (unsigned k=0;k<3;++k) b[k]=a[k]; }
__device__ void sub(const float *a,const float *b,float *out) { for(unsigned k=0;k<3;++k)out[k]=__fsub_rn(a[k],b[k]); }
__device__ void add(const float *a,const float *b,float *out) { for(unsigned k=0;k<3;++k)out[k]=__fadd_rn(a[k],b[k]); }
__device__ void ma(const float *a,float scale,const float *b,float *out) {
    for(unsigned k=0;k<3;++k)out[k]=__fadd_rn(a[k],__fmul_rn(scale,b[k]));
}
__device__ void ma_double(const float *a,double scale,const float *b,float *out) {
    for(unsigned k=0;k<3;++k)out[k]=__double2float_rn(__dadd_rn((double)a[k],__dmul_rn(scale,(double)b[k])));
}
__device__ void scale(const float *a,float value,float *out) { for(unsigned k=0;k<3;++k)out[k]=__fmul_rn(a[k],value); }
__device__ bool contains(const unsigned *ids,unsigned count,unsigned id) {
    for(unsigned i=0;i<count;++i)if(ids[i]==id)return true; return false;
}
__device__ void append(unsigned *ids,unsigned &count,unsigned capacity,unsigned value,unsigned *errors) {
    if(contains(ids,count,value))return;
    if(count>=capacity){atomicOr(errors,1u);return;} ids[count++]=value;
}
struct Pair { float key; int index; };
__device__ bool less(Pair a,Pair b) { return a.key<b.key || (!(b.key<a.key)&&a.index<b.index); }
__device__ void sift(Pair *values,unsigned root,unsigned count) {
    while(root<count/2) {
        unsigned child=root*2+1;
        if(child+1<count&&less(values[child],values[child+1]))++child;
        if(!less(values[root],values[child]))break;
        Pair tmp=values[root];values[root]=values[child];values[child]=tmp;root=child;
    }
}
__device__ void sort(Pair *values,unsigned count) {
    for(unsigned i=count/2;i;--i)sift(values,i-1,count);
    for(unsigned i=count;i>1;--i) {Pair tmp=values[0];values[0]=values[i-1];values[i-1]=tmp;sift(values,0,i-1);}
}
__device__ bool in_winding(const float *vertices,unsigned count,const float *normal,const float *point,float width,bool noedge) {
    for(unsigned i=0;i<count;++i) {
        const float *a=vertices+i*3,*b=vertices+((i+1)%count)*3;
        float delta[3],n[3];sub(b,a,delta);native_cross(delta,normal,n);
        float distance=__fsub_rn(direct_dot(point,n),direct_dot(a,n));
        if(distance<0 || (noedge&&__fmul_rn(distance,distance)<=__fmul_rn(__fmul_rn(width,width),direct_dot(n,n))))return false;
    }
    return true;
}
__device__ void snap(const float *vertices,unsigned count,const float *normal,float *point) {
    bool inside=true;
    for(unsigned i=0;i<count;++i) {
        const float *a=vertices+i*3,*b=vertices+((i+1)%count)*3;
        float delta[3],n[3];sub(b,a,delta);native_cross(delta,normal,n);
        float distance=__fsub_rn(direct_dot(point,n),direct_dot(a,n));
        if(distance<0) {
            inside=false;native_cross(normal,n,delta);
            float dot=direct_dot(delta,point),first=direct_dot(delta,a),last=direct_dot(delta,b);
            if(first<dot&&dot<last) {distance=__fdiv_rn(distance,direct_dot(n,n));ma(point,-distance,n,point);return;}
        }
    }
    if(inside)return;
    float best[3],best_distance=0;
    for(unsigned i=0;i<count;++i) {
        float delta[3];sub(vertices+i*3,point,delta);
        float distance=__fdiv_rn(direct_dot(delta,normal),direct_dot(normal,normal));ma(delta,-distance,normal,delta);
        float dot=direct_dot(delta,delta);
        if(!i||dot<best_distance){add(point,delta,best);best_distance=dot;}
    }
    if(count)copy(best,point);
}
__device__ unsigned clip(const float *input,unsigned count,const float *normal,float distance,
    float *output,unsigned capacity,unsigned *errors) {
    unsigned front=0,back=0;
    for(unsigned i=0;i<count;++i) {float d=__fsub_rn(direct_dot(input+i*3,normal),distance);front+=d>.04f;back+=d<-.04f;}
    if(!front)return 0;
    if(!back){for(unsigned i=0;i<count*3;++i)output[i]=input[i];return count;}
    unsigned size=0;
    for(unsigned i=0;i<count;++i) {
        const float *a=input+i*3,*b=input+((i+1)%count)*3;
        float da=__fsub_rn(direct_dot(a,normal),distance),db=__fsub_rn(direct_dot(b,normal),distance);
        int side=da>.04f?0:da<-.04f?1:2,next=db>.04f?0:db<-.04f?1:2;
        if(side==2||side==0) {
            if(size>=capacity){atomicOr(errors,2u);return 0;}copy(a,output+size++*3);
            if(side==2)continue;
        }
        if(next==2||next==side)continue;
        if(size>=capacity){atomicOr(errors,2u);return 0;}
        float fraction=__fdiv_rn(da,__fsub_rn(da,db));
        for(unsigned k=0;k<3;++k)output[size*3+k]=normal[k]==1?distance:normal[k]==-1?-distance:
            __fadd_rn(a[k],__fmul_rn(fraction,__fsub_rn(b[k],a[k])));
        ++size;
    }
    return native_feedback_clean(output,size,.04f);
}
__device__ void snap_noedge(const float *vertices,unsigned count,const float *normal,float *point,
    float *planes,float *first,float *second,unsigned capacity,unsigned *errors,float margin=.8f,float maxmove=3.2f) {
    snap(vertices,count,normal,point);
    unsigned plane_count=0;
    for(unsigned i=0;i<count;++i) {
        float delta[3],*plane=planes+plane_count*4;sub(vertices+((i+1)%count)*3,vertices+i*3,delta);native_cross(delta,normal,plane);
        if(!native_normalize(plane))continue;plane[3]=direct_dot(vertices+i*3,plane);++plane_count;
    }
    float best[3],width=margin;copy(point,best);
    for(unsigned pass=0;pass<5;++pass) {
        for(unsigned i=0;i<count*3;++i)first[i]=vertices[i];
        unsigned size=count;float *input=first,*output=second;
        for(unsigned p=0;p<plane_count&&size;++p) {
            const float *plane=planes+p*4;float distance=__fadd_rn(plane[3],width);
            size=clip(input,size,plane,distance,output,capacity,errors);float *tmp=input;input=output;output=tmp;
        }
        bool failed=true;float next[3];
        if(size){copy(point,next);snap(input,size,normal,next);float delta[3];sub(next,point,delta);
            failed=native_interp_length(delta)>__dadd_rn((double)maxmove,.04);}
        if(!failed){copy(next,best);if(!pass)break;}
        double step=__dmul_rn((double)margin,ldexp(1.0,-int(pass+1)));
        width=__double2float_rn(__dadd_rn((double)width,failed?-step:step));
    }
    copy(best,point);
}
__device__ bool wall_intersection(const LMVhltTrianWall *walls,unsigned count,const float *p1,const float *p2) {
    for(unsigned i=0;i<count;++i) {
        const auto &wall=walls[i];float bottom=direct_dot(wall.points[0],wall.direction),top=direct_dot(wall.points[1],wall.direction);
        float origin=direct_dot(wall.points[0],wall.normal);
        float front=__fsub_rn(direct_dot(p1,wall.normal),origin),back=__fsub_rn(direct_dot(p2,wall.normal),origin);
        if(((double)front>.04&&(double)back>.04)||((double)front<-.04&&(double)back<-.04))continue;
        float dot1=direct_dot(p1,wall.direction),dot2=direct_dot(p2,wall.direction);
        if((double)fabsf(front)<=.08&&(double)fabsf(back)<=.08) {
            float high=dot1>dot2?dot1:dot2,low=dot1<dot2?dot1:dot2;
            top=top<high?top:high;bottom=bottom>low?bottom:low;
        }else{
            float fraction=__fdiv_rn(front,__fsub_rn(front,back));fraction=fraction<1?fraction:1;fraction=0>fraction?0:fraction;
            float dot=__fadd_rn(dot1,__fmul_rn(fraction,__fsub_rn(dot2,dot1)));
            top=top<dot?top:dot;bottom=bottom>dot?bottom:dot;
        }
        if((double)__fsub_rn(top,bottom)>=-.04)return true;
    }
    return false;
}
__device__ bool far_patch(const float *first,unsigned first_count,const float *center,
    const float *second,unsigned second_count,const float *position) {
    float size1=0,size2=0,delta[3];
    for(unsigned i=0;i<first_count;++i){sub(first+i*3,center,delta);float d=__double2float_rn(native_interp_length(delta));if(d>size1)size1=d;}
    for(unsigned i=0;i<second_count;++i){sub(second+i*3,position,delta);float d=__double2float_rn(native_interp_length(delta));if(d>size2)size2=d;}
    sub(position,center,delta);float distance=__double2float_rn(native_interp_length(delta));
    return (double)distance>__dmul_rn(1.4,(double)__fadd_rn(size1,size2));
}
__device__ void adapted(const LMNativeSmoothFace *surfaces,const LMNativeSmoothEdge *edges,
    const LMNativeInterpLocal &local,const float *position,unsigned surface,float *spot) {
    float delta[3],middle[3],phong[3],remainder[3];sub(position,local.center,delta);
    float dot=direct_dot(delta,local.normal);ma(delta,-dot,local.normal,spot);
    native_phong_normal(surfaces,edges,surface,position,phong);dot=direct_dot(spot,phong);
    float fraction=(double)fabsf(dot)>.04?__fdiv_rn(direct_dot(delta,phong),dot):0;
    fraction=fraction<1?fraction:1;fraction=0>fraction?0:fraction;
    scale(spot,fraction,middle);sub(delta,middle,remainder);
    float distance=__double2float_rn(native_interp_length(spot));
    float unfolded=__double2float_rn(__dadd_rn(native_interp_length(middle),native_interp_length(remainder)));
    if((double)distance>.04&&(double)fabsf(__fsub_rn(unfolded,distance))>.04)scale(spot,__fdiv_rn(unfolded,distance),spot);
}
} // namespace vhlt_trian

namespace vhlt_trian {
__device__ double triangle_cos(unsigned windows) {
    return windows?-0x1.b0c2d77379851p-2:cos(115.0*0x1.921fb54442d18p+1/180.0);
}
__device__ double triangle_sin(unsigned windows) {
    return windows?0x1.d0079302dd768p-1:sin(115.0*0x1.921fb54442d18p+1/180.0);
}
constexpr double pi=0x1.921fb54442d18p+1,triangle=115.0*pi/180.0;
__device__ void purge(LMNativeInterpWedge *points,unsigned count,LMNativeInterpWedge *sorted,unsigned &kept,
    const float *normal,Pair *pairs,int *next,int *prev,int *valid,unsigned windows) {
    for(unsigned i=0;i<count;++i) {
        next[i]=(i+1)%count;prev[i]=(i+count-1)%count;valid[i]=1;
        pairs[i]={direct_dot(points[i].leftspot,points[i].leftdirection),int(i)};
    }
    sort(pairs,count);
    for(unsigned i=0;i<count;++i) {
        unsigned current=unsigned(pairs[i].index);if(!valid[current])continue;valid[current]=2;
        for(unsigned backwards=0;backwards<2;++backwards) {
            float n[3],v[3];
            if(backwards)native_cross(normal,points[current].leftdirection,n);else native_cross(points[current].leftdirection,normal,n);
            native_normalize(n);
            double cosine=triangle_cos(windows),sine=triangle_sin(windows);
            for(unsigned k=0;k<3;++k)v[k]=__double2float_rn(__dmul_rn((double)n[k],cosine));
            ma_double(v,sine,points[current].leftdirection,v);
            int *link=backwards?prev:next;
            while(unsigned(link[current])!=current&&valid[link[current]]!=2) {
                unsigned other=unsigned(link[current]);
                float angle=backwards?native_interp::GetAngle(points[other].leftdirection,points[current].leftdirection,normal):
                                      native_interp::GetAngle(points[current].leftdirection,points[other].leftdirection,normal);
                if((double)fabsf(angle)<=pi/180.0||
                    ((double)native_interp::GetAngleDiff(angle,0)<=pi+.00001&&
                     (double)direct_dot(points[other].leftspot,v)>=__dadd_rn((double)direct_dot(points[current].leftspot,v),-.02))) {
                    valid[other]=0;
                    if(backwards){prev[current]=prev[other];next[prev[current]]=int(current);}
                    else {next[current]=next[other];prev[next[current]]=int(current);}
                }else break;
            }
        }
    }
    kept=0;for(unsigned i=0;i<count;++i)if(valid[i]==2)sorted[kept++]=points[i];
}
__device__ bool square(LMNativeInterpWedge *wedges,unsigned count,unsigned index,const float *normal) {
    auto &a=wedges[index],&b=wedges[(index+1)%count],&c=wedges[(index+2)%count];
    if(a.shape||b.shape)return false;
    float angle=native_interp::GetAngleDiff(native_interp::GetAngle(a.leftdirection,c.leftdirection,normal),0);
    if((double)angle>=triangle)return false;
    float v[3],d1[3],d2[3];sub(a.leftspot,b.leftspot,v);if(!native_interp::GetDirection(v,normal,d1))return false;
    sub(c.leftspot,b.leftspot,v);if(!native_interp::GetDirection(v,normal,d2))return false;
    angle=native_interp::GetAngleDiff(native_interp::GetAngle(d2,d1,normal),0);if((double)angle>=triangle)return false;
    a.shape=3;b.shape=4;
    const float zero[3]{};sub(zero,d1,a.wedgenormal);copy(d2,b.wedgenormal);return true;
}
__device__ void shape(LMNativeInterpWedge *wedges,unsigned count,const float *normal,Pair *pairs) {
    for(unsigned i=0;i<count;++i) {
        auto &a=wedges[i];const auto &b=wedges[(i+1)%count];
        float angle=native_interp::GetAngleDiff(native_interp::GetAngle(a.leftdirection,b.leftdirection,normal),0);
        if(count==1)angle=float(2*pi);
        if((double)angle<=pi+.00001) {
            if((double)angle<triangle){a.shape=0;for(unsigned k=0;k<3;++k)a.wedgenormal[k]=0;}
            else{a.shape=1;float v[3];sub(b.leftspot,a.leftspot,v);native_interp::GetDirection(v,normal,a.wedgenormal);}
        }else{
            a.shape=2;float v[3],n[3];add(b.leftdirection,a.leftdirection,v);native_cross(normal,v,n);
            sub(b.leftdirection,a.leftdirection,v);add(n,v,n);native_interp::GetDirection(n,normal,a.wedgenormal);
        }
    }
    if(count<=2)return;
    for(unsigned i=0;i<count;++i)pairs[i]={direct_dot(wedges[i].leftspot,wedges[i].leftdirection),int(i)};
    sort(pairs,count);
    for(unsigned i=0;i<count;++i){unsigned index=unsigned(pairs[i].index);square(wedges,count,index,normal);square(wedges,count,(index+count-2)%count,normal);}
}
__device__ unsigned hull(const float *vertices,unsigned vertex_count,const LMNativeInterpLocal &local,
    const LMNativeInterpWedge *wedges,unsigned wedge_count,LMNativeInterpHull *spots,LMNativeInterpHull *arc,
    Pair *pairs,float *arc_angles,int *next,int *prev,LMNativeInterpHull *output,unsigned capacity,bool emit,unsigned *errors) {
    unsigned count=0,result=0;
    for(unsigned i=0;i<vertex_count;++i) {
        float v[3];sub(vertices+i*3,local.center,v);float dot=direct_dot(v,local.normal);
        ma(v,-dot,local.normal,spots[count].spot);
        if(native_interp::GetDirection(spots[count].spot,local.normal,spots[count].direction))++count;
    }
    if(!wedge_count) {
        for(unsigned i=0;i<count;++i){float angle=i?native_interp::GetAngle(spots[0].direction,spots[i].direction,local.normal):0;
            pairs[i]={native_interp::GetAngleDiff(angle,0),int(i)};}
        sort(pairs,count);
        for(unsigned i=0;i<count;++i){if(emit){if(result>=capacity){atomicOr(errors,4u);return result;}output[result]=spots[pairs[i].index];}++result;}
        return result;
    }
    for(unsigned i=0;i<wedge_count;++i) {
        const auto &a=wedges[i],&b=wedges[(i+1)%wedge_count];
        for(unsigned j=0;j<count;++j){float angle=native_interp::GetAngle(a.leftdirection,spots[j].direction,local.normal);
            pairs[j]={native_interp::GetAngleDiff(angle,0),int(j)};}
        sort(pairs,count);
        float angle=native_interp::GetAngle(a.leftdirection,b.leftdirection,local.normal);
        angle=wedge_count==1?float(2*pi):native_interp::GetAngleDiff(angle,0);
        copy(a.leftspot,arc[0].spot);copy(a.leftdirection,arc[0].direction);arc_angles[0]=0;next[0]=1;prev[0]=-1;
        unsigned n=1;
        for(unsigned j=0;j<count;++j)if((double)pairs[j].key>=.00001&&(double)pairs[j].key<=__dadd_rn((double)angle,-.00001)) {
            arc[n]=spots[pairs[j].index];arc_angles[n]=pairs[j].key;next[n]=int(n+1);prev[n]=int(n-1);++n;
        }
        copy(b.leftspot,arc[n].spot);copy(b.leftdirection,arc[n].direction);arc_angles[n]=angle;next[n]=-1;prev[n]=int(n-1);
        for(int j=1;next[j]!=-1;j=next[j]) {
            while(prev[j]!=-1) {
                if((double)__fsub_rn(arc_angles[next[j]],arc_angles[prev[j]])<=pi+.00001) {
                    float fraction=native_interp::GetFrac(arc[prev[j]].spot,arc[next[j]].spot,arc[j].direction,local.normal);
                    float length=__fadd_rn(__fmul_rn(__fsub_rn(1.f,fraction),direct_dot(arc[prev[j]].spot,arc[j].direction)),
                                          __fmul_rn(fraction,direct_dot(arc[next[j]].spot,arc[j].direction)));
                    float distance=direct_dot(arc[j].spot,arc[j].direction);
                    if((double)distance<=__dadd_rn((double)length,.00001)) {j=prev[j];next[j]=next[next[j]];prev[next[j]]=j;continue;}
                }
                break;
            }
        }
        for(int j=0;next[j]!=-1;j=next[j]) {
            if(emit){if(result>=capacity){atomicOr(errors,4u);return result;}output[result]=arc[j];}++result;
        }
    }
    return result;
}
} // namespace vhlt_trian

extern "C" __global__ void prepare_vhlt_trian_neighbors(const LMVhltTrianFace *faces,const LMVhltTrianEdge *edges,
    const unsigned *vertex_neighbors,LMVhltTrianConfig c,LMVhltTrianFaceResult *results,unsigned *neighbors,unsigned *errors) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=c.faces)return;
    const auto &face=faces[id];LMVhltTrianFaceResult result{};result.neighbor_first=face.neighbor_first;
    unsigned *list=neighbors+face.neighbor_first;
    vhlt_trian::append(list,result.neighbor_count,face.neighbor_capacity,id,errors);
    for(unsigned i=0;i<face.smooth.count;++i) {
        const auto &edge=edges[face.smooth.first+i];if(!edge.smooth.smooth)continue;
        unsigned other=unsigned(edge.other);
        if((double)direct_dot(face.smooth.normal,faces[other].smooth.normal)<-.00001)continue;
        vhlt_trian::append(list,result.neighbor_count,face.neighbor_capacity,other,errors);
    }
    for(unsigned i=0;i<face.smooth.count;++i) {
        const auto &edge=edges[face.smooth.first+i];if(!edge.smooth.smooth)continue;
        for(unsigned side=0;side<2;++side)for(unsigned j=0;j<edge.neighbor_count[side];++j) {
            unsigned other=vertex_neighbors[edge.neighbor_first[side]+j];
            if((double)direct_dot(face.smooth.normal,faces[other].smooth.normal)<-.00001)continue;
            vhlt_trian::append(list,result.neighbor_count,face.neighbor_capacity,other,errors);
        }
    }
    for(unsigned i=0;i<result.neighbor_count;++i)result.candidates+=faces[list[i]].patch_count;
    results[id]=result;
}
extern "C" __global__ void pack_vhlt_trian_smoothing(const LMVhltTrianFace *faces,const LMVhltTrianEdge *edges,
    unsigned face_count,unsigned edge_count,LMNativeSmoothFace *surfaces,LMNativeSmoothEdge *smooth_edges) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<face_count)surfaces[i]=faces[i].smooth;if(i<edge_count)smooth_edges[i]=edges[i].smooth;
}
extern "C" __global__ void build_vhlt_trian_walls(const LMVhltTrianFace *faces,const LMVhltTrianEdge *edges,
    LMVhltTrianConfig c,LMVhltTrianFaceResult *results,const unsigned *neighbors,LMVhltTrianWall *output,unsigned emit) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=c.faces)return;
    const auto &face=faces[id];auto &result=results[id];unsigned count=0;
    for(unsigned i=0;i<result.neighbor_count;++i) {
        const auto &other=faces[neighbors[result.neighbor_first+i]];
        if((double)direct_dot(face.smooth.normal,other.smooth.normal)<=.1)continue;
        for(unsigned j=0;j<other.smooth.count;++j) {
            const auto &edge=edges[other.smooth.first+j];if(edge.smooth.smooth)continue;
            LMVhltTrianWall wall{};
            for(unsigned side=0;side<2;++side)vhlt_trian::add(edge.vertices[side],face.smooth.offset,wall.points[side]);
            vhlt_trian::sub(wall.points[1],wall.points[0],wall.direction);
            float dot=direct_dot(wall.direction,face.smooth.normal);vhlt_trian::ma(wall.direction,-dot,face.smooth.normal,wall.direction);
            if(!native_normalize(wall.direction))continue;
            native_cross(wall.direction,face.smooth.normal,wall.normal);native_normalize(wall.normal);
            if(emit)output[result.wall_first+count]=wall;++count;
        }
    }
    result.wall_count=count;
}
extern "C" __global__ void prefix_vhlt_trian_faces(LMVhltTrianFaceResult *faces,unsigned count,
    LMVhltTrianTotals *output,unsigned *errors) {
    if(blockIdx.x||threadIdx.x)return;
    LMVhltTrianTotals result{};unsigned long long walls=0,used=0;
    for(unsigned i=0;i<count;++i) {
        faces[i].wall_first=unsigned(walls);faces[i].used_first=unsigned(used);
        walls+=faces[i].wall_count;used+=faces[i].candidates;
        if(walls>0xffffffffull||used>0xffffffffull){atomicOr(errors,8u);return;}
    }
    result.walls=unsigned(walls);result.used_capacity=unsigned(used);*output=result;
}

extern "C" __global__ void build_vhlt_trian_locals(const LMVhltTrianFace *faces,const LMVhltTrianPatch *patches,
    const unsigned *indices,const float *vertices,const LMVhltTrianFaceResult *face_results,const unsigned *neighbors,
    const LMVhltTrianWall *walls,const LMNativeSmoothFace *surfaces,const LMNativeSmoothEdge *smooth_edges,
    LMVhltTrianConfig c,LMVhltTrianWorkspace capacity,unsigned first,unsigned count,unsigned long long stride,
    unsigned char *workspace,LMNativeInterpLocal *locals,LMNativeInterpWedge *output_wedges,LMNativeInterpHull *output_hulls,
    unsigned emit,unsigned *errors) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=count)return;
    unsigned id=first+tid;const auto &patch=patches[id];const auto &face=faces[patch.face];const auto &fr=face_results[patch.face];
    unsigned char *cursor=workspace+(unsigned long long)tid*stride;
    auto *points=reinterpret_cast<LMNativeInterpWedge *>(cursor);cursor+=capacity.points*sizeof(LMNativeInterpWedge);
    auto *sorted=reinterpret_cast<LMNativeInterpWedge *>(cursor);cursor+=capacity.points*sizeof(LMNativeInterpWedge);
    auto *pairs=reinterpret_cast<vhlt_trian::Pair *>(cursor);cursor+=capacity.points*sizeof(vhlt_trian::Pair);
    auto *next=reinterpret_cast<int *>(cursor);cursor+=capacity.points*sizeof(int);
    auto *prev=reinterpret_cast<int *>(cursor);cursor+=capacity.points*sizeof(int);
    auto *valid=reinterpret_cast<int *>(cursor);cursor+=capacity.points*sizeof(int);
    auto *spots=reinterpret_cast<LMNativeInterpHull *>(cursor);cursor+=capacity.winding*sizeof(LMNativeInterpHull);
    auto *arc=reinterpret_cast<LMNativeInterpHull *>(cursor);cursor+=(capacity.winding+2)*sizeof(LMNativeInterpHull);
    auto *arc_angles=reinterpret_cast<float *>(cursor);cursor+=(capacity.winding+2)*sizeof(float);
    auto *planes=reinterpret_cast<float *>(cursor);cursor+=capacity.winding*4*sizeof(float);
    auto *clip1=reinterpret_cast<float *>(cursor);cursor+=capacity.winding*3*sizeof(float);
    auto *clip2=reinterpret_cast<float *>(cursor);
    const float *winding=vertices+(unsigned long long)patch.first*3;
    LMNativeInterpLocal local{};
    if(emit)local=locals[id];
    else {
        vhlt_trian::copy(face.smooth.normal,local.plane_normal);vhlt_trian::copy(face.smooth.normal,local.normal);
        local.plane_distance=__fadd_rn(face.distance,direct_dot(face.smooth.offset,face.smooth.normal));
        vhlt_trian::ma_double(patch.origin,-.5,local.plane_normal,local.center);
        float dot=__fsub_rn(direct_dot(local.center,local.plane_normal),local.plane_distance);
        vhlt_trian::ma(local.center,-dot,local.plane_normal,local.center);
        if(!vhlt_trian::in_winding(winding,patch.count,local.plane_normal,local.center,.8f,true))
            vhlt_trian::snap_noedge(winding,patch.count,local.plane_normal,local.center,planes,clip1,clip2,capacity.winding,errors);
        local.patchnum=int(id);local.vertices=patch.first;local.vertex_count=patch.count;
        local.neighbors=fr.neighbor_first;local.neighbor_count=fr.neighbor_count;
    }
    unsigned point_count=0;
    if(c.enabled)for(unsigned n=0;n<fr.neighbor_count;++n) {
        unsigned surface=neighbors[fr.neighbor_first+n];const auto &other=faces[surface];
        for(unsigned j=0;j<other.patch_count;++j) {
            unsigned candidate=indices[other.patch_first+j];const auto &value=patches[candidate];
            float position[3];vhlt_trian::ma_double(value.origin,-.5,other.smooth.normal,position);
            if(candidate==id||vhlt_trian::in_winding(winding,patch.count,local.plane_normal,position,0,false))continue;
            if(surface!=patch.face&&vhlt_trian::wall_intersection(walls+fr.wall_first,fr.wall_count,local.center,position))continue;
            if(vhlt_trian::far_patch(winding,patch.count,local.center,vertices+(unsigned long long)value.first*3,value.count,position))continue;
            if(point_count>=capacity.points){atomicOr(errors,16u);return;}
            auto &point=points[point_count];point={};point.leftpatchnum=int(candidate);
            vhlt_trian::adapted(surfaces,smooth_edges,local,position,surface,point.leftspot);
            if((double)native_interp::GetDirection(point.leftspot,local.normal,point.leftdirection)<=.08)continue;
            ++point_count;
        }
    }
    for(unsigned i=0;i<point_count;++i) {
        float angle=i?native_interp::GetAngle(points[0].leftdirection,points[i].leftdirection,local.normal):0;
        pairs[i]={native_interp::GetAngleDiff(angle,0),int(i)};
    }
    vhlt_trian::sort(pairs,point_count);for(unsigned i=0;i<point_count;++i)sorted[i]=points[pairs[i].index];
    for(unsigned i=0;i<point_count;++i)points[i]=sorted[i];
    unsigned kept=0;vhlt_trian::purge(points,point_count,sorted,kept,local.normal,pairs,next,prev,valid,c.windows_math);
    vhlt_trian::shape(sorted,kept,local.normal,pairs);
    LMNativeInterpHull *hull_output=emit?output_hulls+local.hulls:nullptr;
    unsigned hull_count=vhlt_trian::hull(winding,patch.count,local,sorted,kept,spots,arc,pairs,arc_angles,next,prev,
                                       hull_output,local.hull_count,emit!=0,errors);
    if(emit) {
        if(kept!=local.wedge_count||hull_count!=local.hull_count){atomicOr(errors,32u);return;}
        for(unsigned i=0;i<kept;++i)output_wedges[local.wedges+i]=sorted[i];
    }else{local.wedge_count=kept;local.hull_count=hull_count;locals[id]=local;}
}
extern "C" __global__ void prefix_vhlt_trian_locals(LMNativeInterpLocal *locals,unsigned count,
    LMVhltTrianTotals *output,unsigned *errors) {
    if(blockIdx.x||threadIdx.x)return;
    unsigned long long wedges=0,hulls=0;
    for(unsigned i=0;i<count;++i) {
        locals[i].wedges=unsigned(wedges);locals[i].hulls=unsigned(hulls);
        wedges+=locals[i].wedge_count;hulls+=locals[i].hull_count;
        if(wedges>0xffffffffull||hulls>0xffffffffull){atomicOr(errors,64u);return;}
    }
    output->wedges=unsigned(wedges);output->hulls=unsigned(hulls);
}
extern "C" __global__ void collect_vhlt_trian_used(const LMVhltTrianFace *faces,const unsigned *indices,
    const LMNativeInterpLocal *locals,const LMNativeInterpWedge *wedges,LMVhltTrianConfig c,
    LMVhltTrianFaceResult *results,unsigned *used,unsigned *errors) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=c.faces)return;
    const auto &face=faces[id];auto &result=results[id];unsigned *out=used+result.used_first;result.used_count=0;
    for(unsigned p=0;p<face.patch_count;++p) {
        unsigned patch=indices[face.patch_first+p];const auto &local=locals[patch];
        vhlt_trian::append(out,result.used_count,result.candidates,patch,errors);
        for(unsigned w=0;w<local.wedge_count;++w)
            vhlt_trian::append(out,result.used_count,result.candidates,unsigned(wedges[local.wedges+w].leftpatchnum),errors);
    }
}

