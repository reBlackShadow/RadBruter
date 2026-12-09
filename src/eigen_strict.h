#pragma once
#include <Eigen/src/Core/util/Macros.h>
#include <Eigen/src/Core/util/ConfigureVectorization.h>
// AVX2 widens independent lanes. Preserve the separately rounded multiplication
// and addition used by the scalar recovery solver instead of enabling Eigen's
// explicit FMA intrinsics as an incidental consequence of /arch:AVX2.
#ifdef EIGEN_VECTORIZE_FMA
#undef EIGEN_VECTORIZE_FMA
#endif
