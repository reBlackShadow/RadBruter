// Device port of VHLT VL34's local interpolation routines (pinned revision
// 13b83f91d093ef146a9a78834578994d85f99d96); also used by SDHLT.
// The angle lists are reduced in their original order without allocating them.
namespace native_interp {
using vec_t = float;
using vec3_t = float[3];
template<class T> struct span {
    const T *data; unsigned count;
    __device__ unsigned size() const { return count; }
    __device__ const T &operator[](unsigned i) const { return data[i]; }
};
struct localtriangulation_t {
    using Wedge = LMNativeInterpWedge;
    using HullPoint = LMNativeInterpHull;
    float normal[3]; int patchnum;
    span<Wedge> sortedwedges;
    span<HullPoint> sortedhullpoints;
};
struct interpolation_t {
    struct Point { int patchnum; float weight; };
    struct Points {
        Point data[4]; unsigned count = 0;
        __device__ void resize(unsigned n) { count = n; }
        __device__ unsigned size() const { return count; }
        __device__ Point &operator[](unsigned i) { return data[i]; }
    } points;
    bool isbiased; float totalweight;
    unsigned *errors;
};
__device__ float VectorNormalize(float *v) { return native_normalize(v); }
__device__ float atan2(float a, float b) { return (float)::atan2((double)a, (double)b); }
#define g_drawlerp false
#define Developer(...) ((void)0)
#define Error(...) do { atomicOr(interp->errors, 8192u); return; } while (0)
__device__ vec_t GetAngle (const vec3_t leftdirection, const vec3_t rightdirection, const vec3_t normal)
{
	vec_t angle;
	vec3_t v;
	
	{ (v)[0] = (rightdirection)[1] * (leftdirection)[2] - (rightdirection)[2] * (leftdirection)[1]; (v)[1] = (rightdirection)[2] * (leftdirection)[0] - (rightdirection)[0] * (leftdirection)[2]; (v)[2] = (rightdirection)[0] * (leftdirection)[1] - (rightdirection)[1] * (leftdirection)[0]; };
	angle = atan2 (( (v)[0] * (normal)[0] + (v)[1] * (normal)[1] + (v)[2] * (normal)[2]), ( (rightdirection)[0] * (leftdirection)[0] + (rightdirection)[1] * (leftdirection)[1] + (rightdirection)[2] * (leftdirection)[2]));

	return angle;
}

__device__ vec_t GetAngleDiff (vec_t angle, vec_t base)
{
	vec_t diff;

	diff = angle - base;
	if (diff < 0)
	{
		diff += 2 * 3.14159265358979323846;
	}
	return diff;
}

__device__ vec_t GetFrac (const vec3_t leftspot, const vec3_t rightspot, const vec3_t direction, const vec3_t normal)
{
	vec3_t v;
	vec_t dot1;
	vec_t dot2;
	vec_t frac;

	{ (v)[0] = (direction)[1] * (normal)[2] - (direction)[2] * (normal)[1]; (v)[1] = (direction)[2] * (normal)[0] - (direction)[0] * (normal)[2]; (v)[2] = (direction)[0] * (normal)[1] - (direction)[1] * (normal)[0]; };
	dot1 = ( (leftspot)[0] * (v)[0] + (leftspot)[1] * (v)[1] + (leftspot)[2] * (v)[2]);
	dot2 = ( (rightspot)[0] * (v)[0] + (rightspot)[1] * (v)[1] + (rightspot)[2] * (v)[2]);
	
	
	if (dot1 >= -0.00001)
	{
		if (g_drawlerp && dot1 > 0.04)
		{
			Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 1.\n");
		}
		frac = 0.0;
	}
	else if (dot2 <= 0.00001)
	{
		if (g_drawlerp && dot2 < -0.04)
		{
			Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 2.\n");
		}
		frac = 1.0;
	}
	else
	{
		frac = dot1 / (dot1 - dot2);
		frac = (((0) > ((((frac) < (1)) ? (frac) : (1)))) ? (0) : ((((frac) < (1)) ? (frac) : (1))));
	}

	return frac;
}

__device__ vec_t GetDirection (const vec3_t spot, const vec3_t normal, vec3_t direction_out)
{
	vec_t dot;

	dot = ( (spot)[0] * (normal)[0] + (spot)[1] * (normal)[1] + (spot)[2] * (normal)[2]);
	{ (direction_out)[0] = (spot)[0] + (-dot) * (normal)[0]; (direction_out)[1] = (spot)[1] + (-dot) * (normal)[1]; (direction_out)[2] = (spot)[2] + (-dot) * (normal)[2]; };
	return VectorNormalize (direction_out);
}

__device__ bool CalcWeight (const localtriangulation_t *lt, const vec3_t spot, vec_t *weight_out)
	
{
	vec3_t direction;
	const localtriangulation_t::HullPoint *hp1;
	const localtriangulation_t::HullPoint *hp2;
	bool istoofar;
	vec_t ratio;

	int i;
	int j;
	vec_t angle;
	
	vec_t frac;
	vec_t len;
	vec_t dist;

	if (GetDirection (spot, lt->normal, direction) <= 2 * 0.04)
	{
		*weight_out = 1.0;
		return true;
	}

	if ((int)lt->sortedhullpoints.size () == 0)
	{
		*weight_out = 0.0;
		return false;
	}

	vec_t best = 0;
    j = 0;
    for (i = 0; i < (int)lt->sortedhullpoints.size(); ++i) {
        angle = GetAngleDiff(GetAngle(lt->sortedhullpoints[i].direction, direction, lt->normal), 0);
        if (i == 0 || angle < best) { best = angle; j = i; }
    }
    hp1 = &lt->sortedhullpoints[j];
	hp2 = &lt->sortedhullpoints[(j + 1) % (int)lt->sortedhullpoints.size ()];

	frac = GetFrac (hp1->spot, hp2->spot, direction, lt->normal);
	
	len = (1 - frac) * ( (hp1->spot)[0] * (direction)[0] + (hp1->spot)[1] * (direction)[1] + (hp1->spot)[2] * (direction)[2]) + frac * ( (hp2->spot)[0] * (direction)[0] + (hp2->spot)[1] * (direction)[1] + (hp2->spot)[2] * (direction)[2]);
	dist = ( (spot)[0] * (direction)[0] + (spot)[1] * (direction)[1] + (spot)[2] * (direction)[2]);
	if (len <= 0.04 / 4 || dist > len + 2 * 0.04)
	{
		istoofar = true;
		ratio = 1.0;
	}
	else if (dist >= len - 0.04)
	{
		istoofar = false; 
		ratio = 1.0; 
	}
	else
	{
		istoofar = false;
		ratio = dist / len;
		ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));
	}

	*weight_out = 1 - ratio;
	return !istoofar;
}

__device__ void CalcInterpolation_Square (const localtriangulation_t *lt, int i, const vec3_t spot, interpolation_t *interp)
{
	const localtriangulation_t::Wedge *w1;
	const localtriangulation_t::Wedge *w2;
	const localtriangulation_t::Wedge *w3;
	vec_t weights[4];
	vec_t dot1;
	vec_t dot2;
	vec_t dot;
	vec3_t normal1;
	vec3_t normal2;
	vec3_t normal;
	vec_t frac;
	vec_t frac_near;
	vec_t frac_far;
	vec_t ratio;
	vec3_t mid_far;
	vec3_t mid_near;
	vec3_t test;
	
	w1 = &lt->sortedwedges[i];
	w2 = &lt->sortedwedges[(i + 1) % (int)lt->sortedwedges.size ()];
	w3 = &lt->sortedwedges[(i + 2) % (int)lt->sortedwedges.size ()];
	if (w1->shape != 3 || w2->shape != 4)
	{
		Error ("CalcInterpolation_Square: internal error: not square.");
	}

	weights[0] = 0.0;
	weights[1] = 0.0;
	weights[2] = 0.0;
	weights[3] = 0.0;

	
	{ (normal1)[0] = (w1->leftdirection)[1] * (lt->normal)[2] - (w1->leftdirection)[2] * (lt->normal)[1]; (normal1)[1] = (w1->leftdirection)[2] * (lt->normal)[0] - (w1->leftdirection)[0] * (lt->normal)[2]; (normal1)[2] = (w1->leftdirection)[0] * (lt->normal)[1] - (w1->leftdirection)[1] * (lt->normal)[0]; };
	VectorNormalize (normal1);
	{ (normal2)[0] = (w2->wedgenormal)[1] * (lt->normal)[2] - (w2->wedgenormal)[2] * (lt->normal)[1]; (normal2)[1] = (w2->wedgenormal)[2] * (lt->normal)[0] - (w2->wedgenormal)[0] * (lt->normal)[2]; (normal2)[2] = (w2->wedgenormal)[0] * (lt->normal)[1] - (w2->wedgenormal)[1] * (lt->normal)[0]; };
	VectorNormalize (normal2);
	dot1 = ( (spot)[0] * (normal1)[0] + (spot)[1] * (normal1)[1] + (spot)[2] * (normal1)[2]) - 0;
	dot2 = ( (spot)[0] * (normal2)[0] + (spot)[1] * (normal2)[1] + (spot)[2] * (normal2)[2]) - ( (w3->leftspot)[0] * (normal2)[0] + (w3->leftspot)[1] * (normal2)[1] + (w3->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac = 0.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac = 1.0;
	}
	else
	{
		frac = dot1 / (dot1 + dot2);
		frac = (((0) > ((((frac) < (1)) ? (frac) : (1)))) ? (0) : ((((frac) < (1)) ? (frac) : (1))));
	}

	dot1 = ( (w3->leftspot)[0] * (normal1)[0] + (w3->leftspot)[1] * (normal1)[1] + (w3->leftspot)[2] * (normal1)[2]) - 0;
	dot2 = 0 - ( (w3->leftspot)[0] * (normal2)[0] + (w3->leftspot)[1] * (normal2)[1] + (w3->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac_near = 1.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac_near = 0.0;
	}
	else
	{
		frac_near = (frac * dot2) / ((1 - frac) * dot1 + frac * dot2);
	}
	{ (mid_near)[0]=(w3->leftspot)[0]*(frac_near);(mid_near)[1]=(w3->leftspot)[1]*(frac_near);(mid_near)[2]=(w3->leftspot)[2]*(frac_near); };

	dot1 = ( (w2->leftspot)[0] * (normal1)[0] + (w2->leftspot)[1] * (normal1)[1] + (w2->leftspot)[2] * (normal1)[2]) - 0;
	dot2 = ( (w1->leftspot)[0] * (normal2)[0] + (w1->leftspot)[1] * (normal2)[1] + (w1->leftspot)[2] * (normal2)[2]) - ( (w3->leftspot)[0] * (normal2)[0] + (w3->leftspot)[1] * (normal2)[1] + (w3->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac_far = 1.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac_far = 0.0;
	}
	else
	{
		frac_far = (frac * dot2) / ((1 - frac) * dot1 + frac * dot2);
	}
	{ (mid_far)[0]=(w1->leftspot)[0]*(1 - frac_far);(mid_far)[1]=(w1->leftspot)[1]*(1 - frac_far);(mid_far)[2]=(w1->leftspot)[2]*(1 - frac_far); };
	{ (mid_far)[0] = (mid_far)[0] + (frac_far) * (w2->leftspot)[0]; (mid_far)[1] = (mid_far)[1] + (frac_far) * (w2->leftspot)[1]; (mid_far)[2] = (mid_far)[2] + (frac_far) * (w2->leftspot)[2]; };

	{ (normal)[0] = (lt->normal)[1] * (w3->leftdirection)[2] - (lt->normal)[2] * (w3->leftdirection)[1]; (normal)[1] = (lt->normal)[2] * (w3->leftdirection)[0] - (lt->normal)[0] * (w3->leftdirection)[2]; (normal)[2] = (lt->normal)[0] * (w3->leftdirection)[1] - (lt->normal)[1] * (w3->leftdirection)[0]; };
	VectorNormalize (normal);
	dot = ( (spot)[0] * (normal)[0] + (spot)[1] * (normal)[1] + (spot)[2] * (normal)[2]) - 0;
	dot1 = (1 - frac_far) * ( (w1->leftspot)[0] * (normal)[0] + (w1->leftspot)[1] * (normal)[1] + (w1->leftspot)[2] * (normal)[2]) + frac_far * ( (w2->leftspot)[0] * (normal)[0] + (w2->leftspot)[1] * (normal)[1] + (w2->leftspot)[2] * (normal)[2]) - 0;
	if (dot <= 0.00001)
	{
		ratio = 0.0;
	}
	else if (dot >= dot1)
	{
		ratio = 1.0;
	}
	else
	{
		ratio = dot / dot1;
		ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));
	}

	{ (test)[0]=(mid_near)[0]*(1 - ratio);(test)[1]=(mid_near)[1]*(1 - ratio);(test)[2]=(mid_near)[2]*(1 - ratio); };
	{ (test)[0] = (test)[0] + (ratio) * (mid_far)[0]; (test)[1] = (test)[1] + (ratio) * (mid_far)[1]; (test)[2] = (test)[2] + (ratio) * (mid_far)[2]; };
	{ (test)[0]=(test)[0]-(spot)[0]; (test)[1]=(test)[1]-(spot)[1]; (test)[2]=(test)[2]-(spot)[2]; };
	if (g_drawlerp && sqrt((double) ((double)((test)[0] * (test)[0]) + (double)( (test)[1] * (test)[1]) + (double)( (test)[2] * (test)[2])) ) > 4 * 0.04)
	{
		Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 12.\n");
	}

	weights[0] += 0.5 * (1 - ratio) * (1 - frac_near);
	weights[3] += 0.5 * (1 - ratio) * frac_near;
	weights[1] += 0.5 * ratio * (1 - frac_far);
	weights[2] += 0.5 * ratio * frac_far;
	
	
	{ (normal1)[0] = (lt->normal)[1] * (w3->leftdirection)[2] - (lt->normal)[2] * (w3->leftdirection)[1]; (normal1)[1] = (lt->normal)[2] * (w3->leftdirection)[0] - (lt->normal)[0] * (w3->leftdirection)[2]; (normal1)[2] = (lt->normal)[0] * (w3->leftdirection)[1] - (lt->normal)[1] * (w3->leftdirection)[0]; };
	VectorNormalize (normal1);
	{ (normal2)[0] = (w1->wedgenormal)[1] * (lt->normal)[2] - (w1->wedgenormal)[2] * (lt->normal)[1]; (normal2)[1] = (w1->wedgenormal)[2] * (lt->normal)[0] - (w1->wedgenormal)[0] * (lt->normal)[2]; (normal2)[2] = (w1->wedgenormal)[0] * (lt->normal)[1] - (w1->wedgenormal)[1] * (lt->normal)[0]; };
	VectorNormalize (normal2);
	dot1 = ( (spot)[0] * (normal1)[0] + (spot)[1] * (normal1)[1] + (spot)[2] * (normal1)[2]) - 0;
	dot2 = ( (spot)[0] * (normal2)[0] + (spot)[1] * (normal2)[1] + (spot)[2] * (normal2)[2]) - ( (w1->leftspot)[0] * (normal2)[0] + (w1->leftspot)[1] * (normal2)[1] + (w1->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac = 0.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac = 1.0;
	}
	else
	{
		frac = dot1 / (dot1 + dot2);
		frac = (((0) > ((((frac) < (1)) ? (frac) : (1)))) ? (0) : ((((frac) < (1)) ? (frac) : (1))));
	}

	dot1 = ( (w1->leftspot)[0] * (normal1)[0] + (w1->leftspot)[1] * (normal1)[1] + (w1->leftspot)[2] * (normal1)[2]) - 0;
	dot2 = 0 - ( (w1->leftspot)[0] * (normal2)[0] + (w1->leftspot)[1] * (normal2)[1] + (w1->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac_near = 1.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac_near = 0.0;
	}
	else
	{
		frac_near = (frac * dot2) / ((1 - frac) * dot1 + frac * dot2);
	}
	{ (mid_near)[0]=(w1->leftspot)[0]*(frac_near);(mid_near)[1]=(w1->leftspot)[1]*(frac_near);(mid_near)[2]=(w1->leftspot)[2]*(frac_near); };

	dot1 = ( (w2->leftspot)[0] * (normal1)[0] + (w2->leftspot)[1] * (normal1)[1] + (w2->leftspot)[2] * (normal1)[2]) - 0;
	dot2 = ( (w3->leftspot)[0] * (normal2)[0] + (w3->leftspot)[1] * (normal2)[1] + (w3->leftspot)[2] * (normal2)[2]) - ( (w1->leftspot)[0] * (normal2)[0] + (w1->leftspot)[1] * (normal2)[1] + (w1->leftspot)[2] * (normal2)[2]);
	if (dot1 <= 0.00001)
	{
		frac_far = 1.0;
	}
	else if (dot2 <= 0.00001)
	{
		frac_far = 0.0;
	}
	else
	{
		frac_far = (frac * dot2) / ((1 - frac) * dot1 + frac * dot2);
	}
	{ (mid_far)[0]=(w3->leftspot)[0]*(1 - frac_far);(mid_far)[1]=(w3->leftspot)[1]*(1 - frac_far);(mid_far)[2]=(w3->leftspot)[2]*(1 - frac_far); };
	{ (mid_far)[0] = (mid_far)[0] + (frac_far) * (w2->leftspot)[0]; (mid_far)[1] = (mid_far)[1] + (frac_far) * (w2->leftspot)[1]; (mid_far)[2] = (mid_far)[2] + (frac_far) * (w2->leftspot)[2]; };

	{ (normal)[0] = (w1->leftdirection)[1] * (lt->normal)[2] - (w1->leftdirection)[2] * (lt->normal)[1]; (normal)[1] = (w1->leftdirection)[2] * (lt->normal)[0] - (w1->leftdirection)[0] * (lt->normal)[2]; (normal)[2] = (w1->leftdirection)[0] * (lt->normal)[1] - (w1->leftdirection)[1] * (lt->normal)[0]; };
	VectorNormalize (normal);
	dot = ( (spot)[0] * (normal)[0] + (spot)[1] * (normal)[1] + (spot)[2] * (normal)[2]) - 0;
	dot1 = (1 - frac_far) * ( (w3->leftspot)[0] * (normal)[0] + (w3->leftspot)[1] * (normal)[1] + (w3->leftspot)[2] * (normal)[2]) + frac_far * ( (w2->leftspot)[0] * (normal)[0] + (w2->leftspot)[1] * (normal)[1] + (w2->leftspot)[2] * (normal)[2]) - 0;
	if (dot <= 0.00001)
	{
		ratio = 0.0;
	}
	else if (dot >= dot1)
	{
		ratio = 1.0;
	}
	else
	{
		ratio = dot / dot1;
		ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));
	}

	{ (test)[0]=(mid_near)[0]*(1 - ratio);(test)[1]=(mid_near)[1]*(1 - ratio);(test)[2]=(mid_near)[2]*(1 - ratio); };
	{ (test)[0] = (test)[0] + (ratio) * (mid_far)[0]; (test)[1] = (test)[1] + (ratio) * (mid_far)[1]; (test)[2] = (test)[2] + (ratio) * (mid_far)[2]; };
	{ (test)[0]=(test)[0]-(spot)[0]; (test)[1]=(test)[1]-(spot)[1]; (test)[2]=(test)[2]-(spot)[2]; };
	if (g_drawlerp && sqrt((double) ((double)((test)[0] * (test)[0]) + (double)( (test)[1] * (test)[1]) + (double)( (test)[2] * (test)[2])) ) > 4 * 0.04)
	{
		Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 13.\n");
	}

	weights[0] += 0.5 * (1 - ratio) * (1 - frac_near);
	weights[1] += 0.5 * (1 - ratio) * frac_near;
	weights[3] += 0.5 * ratio * (1 - frac_far);
	weights[2] += 0.5 * ratio * frac_far;

	interp->isbiased = false;
	interp->totalweight = 1.0;
	interp->points.resize (4);
	interp->points[0].patchnum = lt->patchnum;
	interp->points[0].weight = weights[0];
	interp->points[1].patchnum = w1->leftpatchnum;
	interp->points[1].weight = weights[1];
	interp->points[2].patchnum = w2->leftpatchnum;
	interp->points[2].weight = weights[2];
	interp->points[3].patchnum = w3->leftpatchnum;
	interp->points[3].weight = weights[3];
}

__device__ void CalcInterpolation (const localtriangulation_t *lt, const vec3_t spot, interpolation_t *interp)
	
{
	vec3_t direction;
	const localtriangulation_t::Wedge *w;
	const localtriangulation_t::Wedge *wnext;

	int i;
	int j;
	vec_t angle;
	

	if (GetDirection (spot, lt->normal, direction) <= 2 * 0.04)
	{
		
		interp->isbiased = false;
		interp->totalweight = 1.0;
		interp->points.resize (1);
		interp->points[0].patchnum = lt->patchnum;
		interp->points[0].weight = 1.0;
		return;
	}

	if ((int)lt->sortedwedges.size () == 0) 
	{
		interp->isbiased = true;
		interp->totalweight = 1.0;
		interp->points.resize (1);
		interp->points[0].patchnum = lt->patchnum;
		interp->points[0].weight = 1.0;
		return;
	}
	
	
	vec_t best = 0;
    j = 0;
    for (i = 0; i < (int)lt->sortedwedges.size(); ++i) {
        angle = GetAngleDiff(GetAngle(lt->sortedwedges[i].leftdirection, direction, lt->normal), 0);
        if (i == 0 || angle < best) { best = angle; j = i; }
    }
    w = &lt->sortedwedges[j];
	wnext = &lt->sortedwedges[(j + 1) % (int)lt->sortedwedges.size ()];

	
	switch (w->shape)
	{

	case 3:
	case 4:

	case 0:
		
		{
			vec_t frac;
			vec_t len;
			vec_t dist;
			bool istoofar;
			vec_t ratio;

			frac = GetFrac (w->leftspot, wnext->leftspot, direction, lt->normal);
			
			len = (1 - frac) * ( (w->leftspot)[0] * (direction)[0] + (w->leftspot)[1] * (direction)[1] + (w->leftspot)[2] * (direction)[2]) + frac * ( (wnext->leftspot)[0] * (direction)[0] + (wnext->leftspot)[1] * (direction)[1] + (wnext->leftspot)[2] * (direction)[2]);
			dist = ( (spot)[0] * (direction)[0] + (spot)[1] * (direction)[1] + (spot)[2] * (direction)[2]);
			if (len <= 0.04 / 4 || dist > len + 2 * 0.04)
			{
				istoofar = true;
				ratio = 1.0;
			}
			else if (dist >= len - 0.04)
			{
				istoofar = false;
				ratio = 1.0;
			}
			else
			{
				istoofar = false;
				ratio = dist / len;
				ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));
			}

			if (istoofar)
			{
				interp->isbiased = true;
				interp->totalweight = 1.0;
				interp->points.resize (2);
				interp->points[0].patchnum = w->leftpatchnum;
				interp->points[0].weight = 1 - frac;
				interp->points[1].patchnum = wnext->leftpatchnum;
				interp->points[1].weight = frac;
			}

			else if (w->shape == 3)
			{
				i = w - &lt->sortedwedges[0];
				CalcInterpolation_Square (lt, i, spot, interp);
			}
			else if (w->shape == 4)
			{
				i = w - &lt->sortedwedges[0];
				i = (i - 1 + (int)lt->sortedwedges.size ()) % (int)lt->sortedwedges.size ();
				CalcInterpolation_Square (lt, i, spot, interp);
			}

			else
			{
				interp->isbiased = false;
				interp->totalweight = 1.0;
				interp->points.resize (3);
				interp->points[0].patchnum = lt->patchnum;
				interp->points[0].weight = 1 - ratio;
				interp->points[1].patchnum = w->leftpatchnum;
				interp->points[1].weight = ratio * (1 - frac);
				interp->points[2].patchnum = wnext->leftpatchnum;
				interp->points[2].weight = ratio * frac;
			}
		}
		break;
	case 1:
		
		{
			vec_t dot;
			vec_t dot1;
			vec_t dot2;
			vec_t frac;

			dot1 = ( (w->leftspot)[0] * (w->wedgenormal)[0] + (w->leftspot)[1] * (w->wedgenormal)[1] + (w->leftspot)[2] * (w->wedgenormal)[2]) - ( (spot)[0] * (w->wedgenormal)[0] + (spot)[1] * (w->wedgenormal)[1] + (spot)[2] * (w->wedgenormal)[2]);
			dot2 = ( (wnext->leftspot)[0] * (w->wedgenormal)[0] + (wnext->leftspot)[1] * (w->wedgenormal)[1] + (wnext->leftspot)[2] * (w->wedgenormal)[2]) - ( (spot)[0] * (w->wedgenormal)[0] + (spot)[1] * (w->wedgenormal)[1] + (spot)[2] * (w->wedgenormal)[2]);
			dot = 0 - ( (spot)[0] * (w->wedgenormal)[0] + (spot)[1] * (w->wedgenormal)[1] + (spot)[2] * (w->wedgenormal)[2]);
			

			if (g_drawlerp && (dot1 > dot || dot > dot2))
			{
				Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 3.\n");
			}
			if (dot1 >= -0.00001) 
			{
				interp->isbiased = true;
				interp->totalweight = 1.0;
				interp->points.resize (1);
				interp->points[0].patchnum = w->leftpatchnum;
				interp->points[0].weight = 1.0;
			}
			else if (dot2 <= 0.00001) 
			{
				interp->isbiased = true;
				interp->totalweight = 1.0;
				interp->points.resize (1);
				interp->points[0].patchnum = wnext->leftpatchnum;
				interp->points[0].weight = 1.0;
			}
			else if (dot > 0) 
			{
				frac = dot1 / (dot1 - dot);
				frac = (((0) > ((((frac) < (1)) ? (frac) : (1)))) ? (0) : ((((frac) < (1)) ? (frac) : (1))));

				interp->isbiased = true;
				interp->totalweight = 1.0;
				interp->points.resize (2);
				interp->points[0].patchnum = w->leftpatchnum;
				interp->points[0].weight = 1 - frac;
				interp->points[1].patchnum = lt->patchnum;
				interp->points[1].weight = frac;
			}
			else 
			{
				frac = dot / (dot - dot2);
				frac = (((0) > ((((frac) < (1)) ? (frac) : (1)))) ? (0) : ((((frac) < (1)) ? (frac) : (1))));
			
				interp->isbiased = true;
				interp->totalweight = 1.0;
				interp->points.resize (2);
				interp->points[0].patchnum = lt->patchnum;
				interp->points[0].weight = 1 - frac;
				interp->points[1].patchnum = wnext->leftpatchnum;
				interp->points[1].weight = frac;
			}
		}
		break;
	case 2:
		{
			vec_t len;
			vec_t dist;
			vec_t ratio;

			if (( (spot)[0] * (w->wedgenormal)[0] + (spot)[1] * (w->wedgenormal)[1] + (spot)[2] * (w->wedgenormal)[2]) < 0) 
			{
				len = ( (w->leftspot)[0] * (w->leftdirection)[0] + (w->leftspot)[1] * (w->leftdirection)[1] + (w->leftspot)[2] * (w->leftdirection)[2]);
				dist = ( (spot)[0] * (w->leftdirection)[0] + (spot)[1] * (w->leftdirection)[1] + (spot)[2] * (w->leftdirection)[2]);
				if (g_drawlerp && len <= 0.04)
				{
					Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 4.\n");
				}
				if (dist <= 0.00001)
				{
					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (1);
					interp->points[0].patchnum = lt->patchnum;
					interp->points[0].weight = 1.0;
				}
				else if (dist >= len)
				{
					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (1);
					interp->points[0].patchnum = w->leftpatchnum;
					interp->points[0].weight = 1.0;
				}
				else
				{
					ratio = dist / len;
					ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));

					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (2);
					interp->points[0].patchnum = lt->patchnum;
					interp->points[0].weight = 1 - ratio;
					interp->points[1].patchnum = w->leftpatchnum;
					interp->points[1].weight = ratio;
				}
			}
			else 
			{
				len = ( (wnext->leftspot)[0] * (wnext->leftdirection)[0] + (wnext->leftspot)[1] * (wnext->leftdirection)[1] + (wnext->leftspot)[2] * (wnext->leftdirection)[2]);
				dist = ( (spot)[0] * (wnext->leftdirection)[0] + (spot)[1] * (wnext->leftdirection)[1] + (spot)[2] * (wnext->leftdirection)[2]);
				if (g_drawlerp && len <= 0.04)
				{
					Developer (DEVELOPER_LEVEL_SPAM, "Debug: triangulation: internal error 5.\n");
				}
				if (dist <= 0.00001)
				{
					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (1);
					interp->points[0].patchnum = lt->patchnum;
					interp->points[0].weight = 1.0;
				}
				else if (dist >= len)
				{
					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (1);
					interp->points[0].patchnum = wnext->leftpatchnum;
					interp->points[0].weight = 1.0;
				}
				else
				{
					ratio = dist / len;
					ratio = (((0) > ((((ratio) < (1)) ? (ratio) : (1)))) ? (0) : ((((ratio) < (1)) ? (ratio) : (1))));

					interp->isbiased = true;
					interp->totalweight = 1.0;
					interp->points.resize (2);
					interp->points[0].patchnum = lt->patchnum;
					interp->points[0].weight = 1 - ratio;
					interp->points[1].patchnum = wnext->leftpatchnum;
					interp->points[1].weight = ratio;
				}
			}
		}
		break;
	default:
		Error ("CalcInterpolation: internal error: invalid wedge type.");
		break;
	}
}
#undef g_drawlerp
#undef Developer
#undef Error
} // namespace native_interp
