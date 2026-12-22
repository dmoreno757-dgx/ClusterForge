// CUDA driver API smoke test. No CUDA SDK or third-party headers needed.
// Compile for x86-64 Linux. Verify 256 results from a real GPU kernel.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef unsigned long long DevicePtr;
typedef void *Handle;
#define GET(fn, ...) int (*fn)(__VA_ARGS__) = (int (*)(__VA_ARGS__))dlsym(lib,#fn); \
    if (!fn) { fprintf(stderr,"Missing %s\n", #fn); return 1; }
#define RUN(x) do { int rc=(x); if (rc) { fprintf(stderr,"%s failed with CUDA status %d\n",#x,rc); return 1; } } while(0)
static const char ptx[] =
    ".version 7.0\n.target sm_75\n.address_size 64\n"
    ".visible .entry square(.param .u64 out) {\n"
    " .reg .u32 idx, val; .reg .u64 ptr, off;\n"
    " ld.param.u64 ptr, [out]; mov.u32 idx, %tid.x;\n"
    " mul.wide.u32 off, idx, 4; add.u64 ptr, ptr, off;\n"
    " mul.lo.u32 val, idx, idx; st.global.u32 [ptr], val; ret;\n}\n";
int main(void) {
    void *lib=dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    GET(cuInit, unsigned int)
    GET(cuDeviceGetCount, int *)
    GET(cuDeviceGet, int *, int)
    GET(cuDevicePrimaryCtxRetain, Handle *, int)
    GET(cuCtxSetCurrent, Handle)
    GET(cuModuleLoadData, Handle *, const void *)
    GET(cuModuleGetFunction, Handle *, Handle, const char *)
    GET(cuMemAlloc_v2, DevicePtr *, size_t)
    GET(cuLaunchKernel, Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void **,void **)
    GET(cuMemcpyDtoH_v2, void *, DevicePtr, size_t)
    GET(cuMemFree_v2, DevicePtr)
    GET(cuModuleUnload, Handle)
    GET(cuDevicePrimaryCtxRelease_v2, int)
    Handle ctx, module, fn;
    int n, dev;
    uint32_t output[256];
    DevicePtr ptr;
    RUN(cuInit(0));
    RUN(cuDeviceGetCount(&n));
    if (n!=1) { fprintf(stderr,"Expected one CUDA device, got %d\n",n); return 1; }
    RUN(cuDeviceGet(&dev,0));
    RUN(cuDevicePrimaryCtxRetain(&ctx,dev));
    RUN(cuCtxSetCurrent(ctx));
    RUN(cuModuleLoadData(&module,ptx));
    RUN(cuModuleGetFunction(&fn,module,"square"));
    RUN(cuMemAlloc_v2(&ptr,sizeof output));
    void *args[]={&ptr};
    RUN(cuLaunchKernel(fn,1,1,1,256,1,1,0,NULL,args,NULL));
    RUN(cuMemcpyDtoH_v2(output,ptr,sizeof output));
    for (unsigned i=0;i<256;i++) {
        if (output[i]!=i*i) { fprintf(stderr,"Mismatch at index %u\n",i); return 1; }
    }
    RUN(cuMemFree_v2(ptr));
    RUN(cuModuleUnload(module));
    RUN(cuDevicePrimaryCtxRelease_v2(dev));
    puts("PASS  One scheduled CUDA device. All 256 squares verified.");
    return 0;
}
