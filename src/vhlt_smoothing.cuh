namespace vhlt_smoothing {
struct Matrix { float v[4][3]; };
// Windows UCRT's float acos has FMA and separately rounded paths. Matching
// their range reduction and rational evaluation preserves native angle bits.
// The mode comes from the CRT getter; the CPU floating-point mode is unchanged.
__device__ float native_acos(float x,unsigned mode) {
#ifndef LM_WINDOWS_ARITHMETIC
    return acosf(x);
#else
    if(mode>1)return acosf(x);
    unsigned bits=__float_as_uint(x),absolute=bits&0x7fffffff;
    if(absolute==0x3f800000)return bits>>31?__uint_as_float(0x40490fdb):0.f;
    if(absolute>0x3f800000)return __uint_as_float(absolute|0x00400000);
    if((absolute>>23)<101)return __uint_as_float(0x3fc90fdb);
    float magnitude=__uint_as_float(absolute);
    bool reduced=magnitude>=.5f;
    float z=reduced?__fmul_rn(__fsub_rn(1.f,magnitude),.5f):__fmul_rn(magnitude,magnitude);
    const float a=__uint_as_float(0x3b81ce6b),b=__uint_as_float(0xbc5b3fe1);
    const float c=__uint_as_float(0x3d678bdd),d=__uint_as_float(0x3e3c94dc);
    const float e=__uint_as_float(0x3f561f0d),f=__uint_as_float(0x3f8d6fa5);
    float p,q;
    if(mode) {
        p=__fmaf_rn(-a,z,b);p=__fmaf_rn(p,z,-c);p=__fmaf_rn(p,z,d);p=__fmul_rn(p,z);
        q=__fmaf_rn(-e,z,f);
    } else {
        p=__fsub_rn(b,__fmul_rn(z,a));p=__fsub_rn(__fmul_rn(p,z),c);
        p=__fadd_rn(__fmul_rn(p,z),d);p=__fmul_rn(p,z);
        q=__fsub_rn(f,__fmul_rn(z,e));
    }
    float ratio=__fdiv_rn(p,q);
    constexpr double half_pi=0x1.921fb54442d18p+0,pi=0x1.921fb54442d18p+1,low=0x1.1a62633145c07p-54;
    if(!reduced) {
        double correction=__dadd_rn(low,-(double)__fmul_rn(ratio,x));
        return __double2float_rn(__dadd_rn(half_pi,-__dadd_rn((double)x,-correction)));
    }
    float root=__fsqrt_rn(z);
    if(bits>>31) {
        double correction=__dadd_rn((double)__fmul_rn(root,ratio),-low);
        double sum=__dadd_rn(correction,(double)root);
        return __double2float_rn(__dadd_rn(pi,-__dadd_rn(sum,sum)));
    }
    float high=__uint_as_float(__float_as_uint(root)&0xffff0000);
    float remainder=mode?__fmaf_rn(-high,high,z):__fsub_rn(z,__fmul_rn(high,high));
    float correction=__fdiv_rn(remainder,__fadd_rn(high,root));
    float doubled_root=__fadd_rn(root,root),doubled_correction=__fadd_rn(correction,correction);
    float tail=mode?__fmaf_rn(ratio,doubled_root,doubled_correction):
                    __fadd_rn(__fmul_rn(doubled_root,ratio),doubled_correction);
    return __fadd_rn(tail,__fadd_rn(high,high));
#endif
}
__device__ bool equal_vector(const float *a,const float *b) {
    for(unsigned k=0;k<3;++k) if((double)fabsf(__fsub_rn(a[k],b[k]))>.004) return false;
    return true;
}
__device__ double ddot(const double *a, const double *b) {
    return __dadd_rn(__dadd_rn(__dmul_rn(a[0],b[0]), __dmul_rn(a[1],b[1])), __dmul_rn(a[2],b[2]));
}
__device__ void dcross(const double *a, const double *b, double *v) {
    for (unsigned c=0;c<3;++c) { unsigned x=(c+1)%3,y=(c+2)%3; v[c]=__dadd_rn(__dmul_rn(a[x],b[y]),-__dmul_rn(a[y],b[x])); }
}
__device__ Matrix world_to_texture(const LMVhltSmoothFace &face) {
    Matrix m{};
    for(unsigned c=0;c<3;++c) { m.v[c][0]=face.texture[0][c]; m.v[c][1]=face.texture[1][c]; m.v[c][2]=face.normal[c]; }
    m.v[3][0]=face.texture[0][3]; m.v[3][1]=face.texture[1][3]; m.v[3][2]=-face.distance;
    return m;
}
__device__ void apply(const Matrix &m,const float *input,float *output) {
    for(unsigned c=0;c<3;++c) {
        output[c]=m.v[3][c];
        for(unsigned i=0;i<3;++i) output[c]=__fadd_rn(output[c],__fmul_rn(input[i],m.v[i][c]));
    }
}
__device__ float sign(const Matrix &m) { float cross[3]; native_cross(m.v[0],m.v[1],cross); return direct_dot(cross,m.v[2]); }
__device__ void multiply(const Matrix &a,const Matrix &b,Matrix &out) {
    for(unsigned c=0;c<3;++c) for(unsigned j=0;j<4;++j) {
        float v=__fadd_rn(__fmul_rn(a.v[0][c],b.v[j][0]),__fmul_rn(a.v[1][c],b.v[j][1]));
        v=__fadd_rn(v,__fmul_rn(a.v[2][c],b.v[j][2]));
        out.v[j][c]=__fadd_rn(v,__fmul_rn(a.v[3][c],j==3?1.f:0.f));
    }
}
__device__ bool inverse(const Matrix &m,Matrix &out) {
    double s[4],t[4],p[4],normal[3],axes[2][3],origin[3];
    for(unsigned i=0;i<4;++i) { s[i]=m.v[i][0]; t[i]=m.v[i][1]; p[i]=m.v[i][2]; }
    double a=ddot(s,s),b=ddot(t,t),c=ddot(p,p);
    double eps2=__dmul_rn(.00001,.00001);
    if(a<=eps2||b<=eps2||c<=eps2) return false;
    dcross(s,t,normal); double det=ddot(normal,p);
    double limit=__dmul_rn(__dmul_rn(__dmul_rn(__dmul_rn(a,b),c),.00001),.00001);
    if(__dmul_rn(det,det)<=limit) return false;
    double scale=__ddiv_rn(1.0,det);
    dcross(t,p,axes[0]); dcross(p,s,axes[1]);
    for(unsigned i=0;i<3;++i) {
        normal[i]=__dmul_rn(normal[i],scale);
        axes[0][i]=__dmul_rn(axes[0][i],scale); axes[1][i]=__dmul_rn(axes[1][i],scale);
        origin[i]=__dmul_rn(normal[i],-p[3]);
        origin[i]=__dadd_rn(origin[i],__dmul_rn(-s[3],axes[0][i]));
        origin[i]=__dadd_rn(origin[i],__dmul_rn(-t[3],axes[1][i]));
        out.v[0][i]=__double2float_rn(axes[0][i]); out.v[1][i]=__double2float_rn(axes[1][i]);
        out.v[2][i]=__double2float_rn(normal[i]); out.v[3][i]=__double2float_rn(origin[i]);
    }
    return true;
}
__device__ bool translate(const LMVhltSmoothFace &face,const LMVhltSmoothFace &other,
                          const LMVhltSmoothEdge &edge,const float *vertices,Matrix &forward,Matrix &back) {
    Matrix world[2]={world_to_texture(face),world_to_texture(other)},edge_to_tex[2]{},inv[2];
    const float up[3]={0,0,1};
    for(unsigned side=0;side<2;++side) {
        float point[2][3],axis[2][3];
        for(unsigned end=0;end<2;++end) { apply(world[side],vertices+size_t(edge.vertices[end])*3,point[end]); point[end][2]=0; }
        for(unsigned c=0;c<3;++c) axis[0][c]=__fsub_rn(point[1][c],point[0][c]);
        float length=native_length(axis[0]); native_cross(up,axis[0],axis[1]);
        if(sign(world[side])<0) for(unsigned c=0;c<3;++c) axis[1][c]=-axis[1][c];
        for(unsigned c=0;c<3;++c) {
            edge_to_tex[side].v[0][c]=axis[0][c]; edge_to_tex[side].v[1][c]=axis[1][c];
            edge_to_tex[side].v[2][c]=__fmul_rn(up[c],length); edge_to_tex[side].v[3][c]=point[0][c];
        }
        if(!inverse(edge_to_tex[side],inv[side])) return false;
    }
    multiply(edge_to_tex[1],inv[0],forward); multiply(edge_to_tex[0],inv[1],back); return true;
}
__device__ double threshold(const LMVhltSmoothFace &a,const LMVhltSmoothFace &b,float secondary) {
    float value=a.smooth>b.smooth?a.smooth:b.smooth;
    if(a.texture_id!=b.texture_id) value=value>secondary?value:secondary;
    if((double)value>=1.0-.00001) value=2;
    double lower=__dadd_rn((double)value,-.00001);
    return lower>.00001?lower:.00001;
}

__device__ unsigned clip(const float *input,unsigned count,const float *normal,float distance,
                         float *output,unsigned capacity,unsigned *errors) {
    unsigned front=0,back=0;
    for(unsigned i=0;i<count;++i) {
        float d=__fsub_rn(direct_dot(input+i*3,normal),distance);
        front+=d>.16f; back+=d<-.16f;
    }
    if(!front) return 0;
    if(!back) { for(unsigned i=0;i<count*3;++i) output[i]=input[i]; return count; }
    unsigned size=0;
    for(unsigned i=0;i<count;++i) {
        const float *a=input+i*3,*b=input+((i+1)%count)*3;
        float da=__fsub_rn(direct_dot(a,normal),distance),db=__fsub_rn(direct_dot(b,normal),distance);
        int side=da>.16f?0:da<-.16f?1:2,next=db>.16f?0:db<-.16f?1:2;
        if(side==2||side==0) {
            if(size>=capacity) { atomicOr(errors,1u); return 0; }
            for(unsigned c=0;c<3;++c) output[size*3+c]=a[c]; ++size;
            if(side==2) continue;
        }
        if(next==2||next==side) continue;
        if(size>=capacity) { atomicOr(errors,1u); return 0; }
        float fraction=__fdiv_rn(da,__fsub_rn(da,db));
        for(unsigned c=0;c<3;++c) output[size*3+c]=normal[c]==1?distance:normal[c]==-1?-distance:
            __fadd_rn(a[c],__fmul_rn(fraction,__fsub_rn(b[c],a[c])));
        ++size;
    }
    return native_feedback_clean(output,size,.16f);
}
__device__ bool intersects(unsigned test,unsigned candidate,const LMVhltSmoothFace *faces,
    const float *windings,const unsigned *counts,const float *planes,float *first,float *second,
    unsigned capacity,unsigned *errors) {
    const auto &face=faces[candidate]; unsigned count=counts[candidate];
    for(unsigned i=0;i<count*3;++i) first[i]=windings[size_t(face.first)*3+i];
    const auto &boundary=faces[test]; float *input=first,*output=second;
    for(unsigned p=0;p<boundary.count&&count;++p) {
        const float *plane=planes+size_t(boundary.first+p)*4;
        if(!plane[0]&&!plane[1]&&!plane[2]) continue;
        count=clip(input,count,plane,plane[3],output,capacity,errors);
        float *swap=input;input=output;output=swap;
    }
    return count!=0;
}
__device__ int next_face(unsigned &edge_id,unsigned &end,unsigned face_id,int &following,
    float &angle,float *normal,const LMVhltSmoothFace *faces,const LMVhltSmoothEdge *edges,
    const int *occurrences,const float *vertices,unsigned acos_mode) {
    const auto &face=faces[face_id]; for(unsigned c=0;c<3;++c) normal[c]=face.normal[c];
    unsigned vertex=edges[edge_id].vertices[end]; int edge=0,next=0; unsigned a=0,b=0;
    for(unsigned i=0;i<face.count;++i) {
        int e=occurrences[face.first+i]; unsigned id=e<0?unsigned(-(long long)e):unsigned(e);
        if(edges[id].vertices[0]==edges[id].vertices[1]) continue;
        if(id==edge_id) { edge=e; ++a; }
        else if(edges[id].vertices[0]==vertex||edges[id].vertices[1]==vertex) { next=e; ++b; }
    }
    if(a!=1||b!=1) return -1;
    unsigned id1=edge<0?unsigned(-(long long)edge):unsigned(edge),id2=next<0?unsigned(-(long long)next):unsigned(next);
    unsigned v11=edges[id1].vertices[edge>0?0:1],v12=edges[id1].vertices[edge>0?1:0];
    unsigned v21=edges[id2].vertices[next>0?0:1],v22=edges[id2].vertices[next>0?1:0];
    unsigned x,y;
    if(vertex==v12&&vertex==v21&&vertex!=v11&&vertex!=v22) { x=v11;y=v22;end=next>0?0:1; }
    else if(vertex==v11&&vertex==v22&&vertex!=v12&&vertex!=v21) { x=v12;y=v21;end=next>0?1:0; }
    else return -1;
    float first[3],second[3];
    for(unsigned c=0;c<3;++c) {
        first[c]=__fsub_rn(vertices[size_t(x)*3+c],vertices[size_t(vertex)*3+c]);
        second[c]=__fsub_rn(vertices[size_t(y)*3+c],vertices[size_t(vertex)*3+c]);
    }
    native_normalize(first);native_normalize(second);
    float dot=direct_dot(first,second); dot=dot>1?1:dot<-1?-1:dot;
    angle=native_acos(dot,acos_mode); edge_id=id2;
    const auto &share=edges[id2]; if(share.faces[0]<0||share.faces[1]<0) return 1;
    if(share.faces[0]==int(face_id)&&share.faces[1]!=int(face_id)) following=share.faces[1];
    else if(share.faces[1]==int(face_id)&&share.faces[0]!=int(face_id)) following=share.faces[0];
    else return -1;
    return 0;
}
} // namespace vhlt_smoothing

extern "C" __global__ void prepare_vhlt_smooth_faces(const LMVhltSmoothFace *faces,
    const LMVhltSmoothEdge *edges,const int *occurrences,const float *vertices,LMVhltSmoothConfig c,
    float *windings,unsigned *counts,float *planes) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=c.faces)return;
    const auto &face=faces[id];float *polygon=windings+size_t(face.first)*3;
    for(unsigned i=0;i<face.count;++i) {
        int e=occurrences[face.first+i];unsigned edge=e<0?unsigned(-(long long)e):unsigned(e);
        unsigned a=edges[edge].vertices[e<0?1:0],b=edges[edge].vertices[e<0?0:1];
        float start[3],end[3],delta[3],normal[3];
        for(unsigned k=0;k<3;++k) {
            polygon[i*3+k]=vertices[size_t(a)*3+k];
            start[k]=__fadd_rn(vertices[size_t(a)*3+k],face.offset[k]);
            end[k]=__fadd_rn(vertices[size_t(b)*3+k],face.offset[k]);
            delta[k]=__fsub_rn(end[k],start[k]);
        }
        native_cross(delta,face.normal,normal);native_normalize(normal);
        for(unsigned k=0;k<3;++k) planes[size_t(face.first+i)*4+k]=normal[k];
        planes[size_t(face.first+i)*4+3]=direct_dot(start,normal);
    }
    unsigned count=native_feedback_clean(polygon,face.count,.04f);counts[id]=count;
    for(unsigned i=0;i<count;++i)for(unsigned k=0;k<3;++k)polygon[i*3+k]=__fadd_rn(polygon[i*3+k],face.offset[k]);
}

extern "C" __global__ void prepare_vhlt_smooth_edges(const LMVhltSmoothFace *faces,
    LMVhltSmoothEdge *edges,const float *vertices,const unsigned *offsets,const unsigned *visits,LMVhltSmoothConfig config) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=config.edges) return;
    auto &edge=edges[id]; edge.faces[0]=edge.faces[1]=-1;
    // A release BSP can reuse an edge more than once on either side. Follow
    // native face/edge visit order, including its retained intermediate state.
    for(unsigned visit=offsets[id];visit<offsets[id+1];++visit) {
    unsigned value=visits[visit]; edge.faces[value&1]=int(value>>1);
    if(edge.faces[0]<0||edge.faces[1]<0) continue;
    const auto &a=faces[edge.faces[0]],&b=faces[edge.faces[1]];
    if(a.plane==b.plane&&a.side==b.side) {
        edge.coplanar=1; edge.cosine=1;
        for(unsigned c=0;c<3;++c) edge.normal[c]=a.normal[c];
    } else {
        edge.cosine=direct_dot(a.normal,b.normal);
        if((double)edge.cosine>1.0-.00001) {
            edge.coplanar=1; edge.cosine=1;
            for(unsigned c=0;c<3;++c) edge.normal[c]=a.normal[c];
        } else {
            // The native comparison promotes both operands to double.
            float smooth=a.smooth>b.smooth?a.smooth:b.smooth;
            if(a.texture_id!=b.texture_id) smooth=smooth>config.secondary_threshold?smooth:config.secondary_threshold;
            if((double)smooth>=1.0-.00001) smooth=2;
            double limit=__dadd_rn((double)smooth,-.00001); if(!(limit>.00001)) limit=.00001;
            if((double)edge.cosine>=limit) {
                for(unsigned c=0;c<3;++c) edge.normal[c]=__fadd_rn(a.normal[c],b.normal[c]);
                native_normalize(edge.normal);
            }
        }
    }
    bool compatible=vhlt_smoothing::equal_vector(a.translucent,b.translucent);
    for(unsigned c=0;c<2;++c) compatible &= (double)fabsf(__fsub_rn(a.cone[c],b.cone[c]))<=.00001;
    if(!compatible) { edge.coplanar=0; for(float &v:edge.normal) v=0; }
    const float zero[3]={0,0,0};
    if(!vhlt_smoothing::equal_vector(edge.normal,zero)) edge.smooth=1;
    if(edge.smooth) {
        vhlt_smoothing::Matrix forward{},back{};
        if(!vhlt_smoothing::translate(a,b,edge,vertices,forward,back)) {
            edge.smooth=edge.coplanar=0; for(float &v:edge.normal) v=0;
        } else {
            for(unsigned side=0;side<2;++side) for(unsigned row=0;row<4;++row) for(unsigned c=0;c<3;++c)
                edge.matrices[side][row][c]=side?back.v[row][c]:forward.v[row][c];
        }
    }
    }
}

extern "C" __global__ void build_vhlt_vertex_normals(const LMVhltSmoothFace *faces,
    LMVhltSmoothEdge *edges,const int *occurrences,const float *vertices,const float *windings,
    const unsigned *counts,const float *planes,LMVhltSmoothConfig c,unsigned first_edge,unsigned edge_count,
    float *workspace,int *neighbors,unsigned *errors) {
    unsigned task=blockIdx.x*blockDim.x+threadIdx.x;if(task>=edge_count*2)return;
    unsigned id=first_edge+task/2,end=task%2;auto &edge=edges[id];if(!edge.smooth)return;
    if(edge.vertices[0]==edge.vertices[1]) {
        for(unsigned k=0;k<3;++k)edge.vertex_normal[end][k]=edge.normal[k];
        if(!end)edge.diagnostics|=16;return;
    }
    int list[198];unsigned n=0,diagnostics=0;float angles=0,normal_sum[3]={0,0,0};
    float *a=workspace+size_t(task)*c.capacity*6,*b=a+c.capacity*3;
    const auto &left=faces[edge.faces[0]],&right=faces[edge.faces[1]];
    for(unsigned side=0;side<2;++side) {
        int base=edge.faces[side],next=base;unsigned edge_next=id,end_next=end;
        for(unsigned iteration=0;;) {
            int current=next;float angle,normal[3];
            int result=vhlt_smoothing::next_face(edge_next,end_next,unsigned(current),next,angle,normal,
                                                faces,edges,occurrences,vertices,c.acos_mode);
            ++iteration;
            if(result<0){diagnostics|=1;break;}
            if(iteration>=100){diagnostics|=2;break;}
            if((double)direct_dot(normal,left.normal)<=.00001||(double)direct_dot(normal,right.normal)<=.00001)break;
            if((double)direct_dot(edge.normal,normal)<vhlt_smoothing::threshold(faces[base],faces[current],c.secondary_threshold))break;
            if(current!=edge.faces[0]&&current!=edge.faces[1]&&
                (vhlt_smoothing::intersects(unsigned(edge.faces[0]),unsigned(current),faces,windings,counts,planes,a,b,c.capacity,errors)||
                 vhlt_smoothing::intersects(unsigned(edge.faces[1]),unsigned(current),faces,windings,counts,planes,a,b,c.capacity,errors))) {
                diagnostics|=4;break;
            }
            angles=__fadd_rn(angles,angle);
            for(unsigned k=0;k<3;++k)normal_sum[k]=__fadd_rn(normal_sum[k],__fmul_rn(angle,normal[k]));
            bool present=current==edge.faces[0]||current==edge.faces[1];
            for(unsigned i=0;i<n;++i)present|=list[i]==current;
            if(!present) {
                if(n>=198){atomicOr(errors,2u);return;}list[n++]=current;
            }
            if(result!=0||next==base)break;
        }
    }
    if((double)angles<.00001) { for(unsigned k=0;k<3;++k)normal_sum[k]=edge.normal[k];diagnostics|=8; }
    else native_normalize(normal_sum);
    for(unsigned k=0;k<3;++k)edge.vertex_normal[end][k]=normal_sum[k];
    edge.neighbor_count[end]=n;
    for(unsigned i=0;i<n;++i)neighbors[(size_t(id)*2+end)*198+i]=list[n-i-1];
    if(diagnostics)atomicOr(&edge.diagnostics,diagnostics);
}
extern "C" __global__ void finalize_vhlt_smooth_edges(LMVhltSmoothEdge *edges,unsigned count) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
    auto &edge=edges[id];if(!edge.coplanar)return;
    for(unsigned end=0;end<2;++end)
        if(!vhlt_smoothing::equal_vector(edge.vertex_normal[end],edge.normal))edge.coplanar=0;
}
extern "C" __global__ void pack_vhlt_normal_scene(const LMVhltSmoothFace *faces,
    const LMVhltSmoothEdge *edges,const int *occurrences,const float *vertices,unsigned count,
    LMNativeSmoothFace *normal_faces,LMNativeSmoothEdge *normal_edges) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
    const auto &face=faces[id];auto &out=normal_faces[id];
    for(unsigned k=0;k<3;++k) { out.normal[k]=face.normal[k];out.center[k]=face.center[k];out.offset[k]=face.offset[k]; }
    out.special=face.special;out.first=face.first;out.count=face.count;
    for(unsigned j=0;j<face.count;++j) {
        int index=occurrences[face.first+j];unsigned edge=index<0?unsigned(-(long long)index):unsigned(index);
        const auto &share=edges[edge];auto &value=normal_edges[face.first+j];
        for(unsigned k=0;k<3;++k) {
            value.start[k]=vertices[size_t(share.vertices[index>0?0:1])*3+k];
            value.end[k]=vertices[size_t(share.vertices[index>0?1:0])*3+k];
            value.normal[k]=share.normal[k];
            value.vertex_normal[0][k]=share.vertex_normal[index>0?0:1][k];
            value.vertex_normal[1][k]=share.vertex_normal[index>0?1:0][k];
        }
        value.smooth=share.smooth;value.coplanar=share.coplanar;
    }
}
extern "C" __global__ void calculate_vhlt_normals(const LMNativeSmoothFace *faces,
    const LMNativeSmoothEdge *edges,const LMVhltNormalQuery *queries,unsigned count,float *normals) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
    float *value=normals+size_t(id)*6;
    if(queries[id].reverse) for(unsigned k=0;k<3;++k)value[k]=queries[id].position[k];
    else native_phong_normal(faces,edges,queries[id].face,queries[id].position,value);
    for(unsigned k=0;k<3;++k)value[k+3]=__fsub_rn(0.f,value[k]);
}
