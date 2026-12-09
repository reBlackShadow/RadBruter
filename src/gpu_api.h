#pragma once
#include "platform.h"
#include <cuda.h>
#include <nvrtc.h>

namespace lm {
// Bind only when the GPU service starts. The executable has no CUDA imports.
class GpuApi {
#ifdef _WIN32
    SharedLibrary driver{"nvcuda.dll"};
    SharedLibrary builtins{executable_path().parent_path() / "bin" / "nvrtc-builtins64_129.dll"};
    SharedLibrary compiler{executable_path().parent_path() / "bin" / "nvrtc64_120_0.dll"};
#else
    SharedLibrary driver{"libcuda.so.1"};
    SharedLibrary builtins{executable_path().parent_path() / "bin" / "libnvrtc-builtins.so.12.9"};
    SharedLibrary compiler{executable_path().parent_path() / "bin" / "libnvrtc.so.12"};
#endif

  public:
    decltype(&::cuCtxSetCurrent) cuCtxSetCurrent = nullptr;
    decltype(&::cuCtxSetLimit) cuCtxSetLimit = nullptr;
    decltype(&::cuCtxSynchronize) cuCtxSynchronize = nullptr;
    decltype(&::cuDeviceGet) cuDeviceGet = nullptr;
    decltype(&::cuDeviceGetCount) cuDeviceGetCount = nullptr;
    decltype(&::cuMemGetInfo) cuMemGetInfo = nullptr;
    decltype(&::cuDeviceGetAttribute) cuDeviceGetAttribute = nullptr;
    decltype(&::cuDevicePrimaryCtxRetain) cuDevicePrimaryCtxRetain = nullptr;
    decltype(&::cuDevicePrimaryCtxRelease) cuDevicePrimaryCtxRelease = nullptr;
    decltype(&::cuDevicePrimaryCtxSetFlags) cuDevicePrimaryCtxSetFlags = nullptr;
    decltype(&::cuEventCreate) cuEventCreate = nullptr;
    decltype(&::cuEventElapsedTime) cuEventElapsedTime = nullptr;
    decltype(&::cuEventDestroy) cuEventDestroy = nullptr;
    decltype(&::cuEventRecord) cuEventRecord = nullptr;
    decltype(&::cuEventSynchronize) cuEventSynchronize = nullptr;
    decltype(&::cuFuncLoad) cuFuncLoad = nullptr;
    decltype(&::cuGetErrorString) cuGetErrorString = nullptr;
    decltype(&::cuInit) cuInit = nullptr;
    decltype(&::cuLaunchKernel) cuLaunchKernel = nullptr;
    decltype(&::cuStreamBeginCapture) cuStreamBeginCapture = nullptr;
    decltype(&::cuStreamEndCapture) cuStreamEndCapture = nullptr;
    decltype(&::cuGraphInstantiate) cuGraphInstantiate = nullptr;
    decltype(&::cuGraphLaunch) cuGraphLaunch = nullptr;
    decltype(&::cuGraphDestroy) cuGraphDestroy = nullptr;
    decltype(&::cuGraphExecDestroy) cuGraphExecDestroy = nullptr;
    decltype(&::cuMemAlloc) cuMemAlloc = nullptr;
    decltype(&::cuMemFree) cuMemFree = nullptr;
    decltype(&::cuMemFreeHost) cuMemFreeHost = nullptr;
    decltype(&::cuMemHostAlloc) cuMemHostAlloc = nullptr;
    decltype(&::cuMemHostGetDevicePointer) cuMemHostGetDevicePointer = nullptr;
    decltype(&::cuModuleGetFunction) cuModuleGetFunction = nullptr;
    decltype(&::cuModuleLoadData) cuModuleLoadData = nullptr;
    decltype(&::cuModuleUnload) cuModuleUnload = nullptr;
    decltype(&::cuStreamCreate) cuStreamCreate = nullptr;
    decltype(&::cuStreamDestroy) cuStreamDestroy = nullptr;
    decltype(&::cuStreamSynchronize) cuStreamSynchronize = nullptr;
    decltype(&::nvrtcCompileProgram) nvrtcCompileProgram = nullptr;
    decltype(&::nvrtcCreateProgram) nvrtcCreateProgram = nullptr;
    decltype(&::nvrtcDestroyProgram) nvrtcDestroyProgram = nullptr;
    decltype(&::nvrtcGetErrorString) nvrtcGetErrorString = nullptr;
    decltype(&::nvrtcGetPTX) nvrtcGetPTX = nullptr;
    decltype(&::nvrtcGetPTXSize) nvrtcGetPTXSize = nullptr;
    decltype(&::nvrtcGetProgramLog) nvrtcGetProgramLog = nullptr;
    decltype(&::nvrtcGetProgramLogSize) nvrtcGetProgramLogSize = nullptr;
    decltype(&::nvrtcVersion) nvrtcVersion = nullptr;

    GpuApi() {
#define RB_STRING_IMPL(value) #value
#define RB_STRING(value) RB_STRING_IMPL(value)
#define RB_BIND(library, name) name = reinterpret_cast<decltype(name)>(library.symbol(RB_STRING(name)))
        RB_BIND(driver, cuCtxSetCurrent);
        RB_BIND(driver, cuCtxSetLimit);
        RB_BIND(driver, cuCtxSynchronize);
        RB_BIND(driver, cuDeviceGet);
        RB_BIND(driver, cuDeviceGetCount);
        RB_BIND(driver, cuMemGetInfo);
        RB_BIND(driver, cuDeviceGetAttribute);
        RB_BIND(driver, cuDevicePrimaryCtxRetain);
        RB_BIND(driver, cuDevicePrimaryCtxRelease);
        RB_BIND(driver, cuDevicePrimaryCtxSetFlags);
        RB_BIND(driver, cuEventCreate);
        RB_BIND(driver, cuEventElapsedTime);
        RB_BIND(driver, cuEventDestroy);
        RB_BIND(driver, cuEventRecord);
        RB_BIND(driver, cuEventSynchronize);
        RB_BIND(driver, cuFuncLoad);
        RB_BIND(driver, cuGetErrorString);
        RB_BIND(driver, cuInit);
        RB_BIND(driver, cuLaunchKernel);
        RB_BIND(driver, cuStreamBeginCapture);
        RB_BIND(driver, cuStreamEndCapture);
        RB_BIND(driver, cuGraphInstantiate);
        RB_BIND(driver, cuGraphLaunch);
        RB_BIND(driver, cuGraphDestroy);
        RB_BIND(driver, cuGraphExecDestroy);
        RB_BIND(driver, cuMemAlloc);
        RB_BIND(driver, cuMemFree);
        RB_BIND(driver, cuMemFreeHost);
        RB_BIND(driver, cuMemHostAlloc);
        RB_BIND(driver, cuMemHostGetDevicePointer);
        RB_BIND(driver, cuModuleGetFunction);
        RB_BIND(driver, cuModuleLoadData);
        RB_BIND(driver, cuModuleUnload);
        RB_BIND(driver, cuStreamCreate);
        RB_BIND(driver, cuStreamDestroy);
        RB_BIND(driver, cuStreamSynchronize);
        RB_BIND(compiler, nvrtcCompileProgram);
        RB_BIND(compiler, nvrtcCreateProgram);
        RB_BIND(compiler, nvrtcDestroyProgram);
        RB_BIND(compiler, nvrtcGetErrorString);
        RB_BIND(compiler, nvrtcGetPTX);
        RB_BIND(compiler, nvrtcGetPTXSize);
        RB_BIND(compiler, nvrtcGetProgramLog);
        RB_BIND(compiler, nvrtcGetProgramLogSize);
        RB_BIND(compiler, nvrtcVersion);
#undef RB_BIND
#undef RB_STRING
#undef RB_STRING_IMPL
    }
};
inline GpuApi &gpu_api() {
    static GpuApi api;
    return api;
}
} // namespace lm
