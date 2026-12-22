// No argument runs the smoke test. A duration runs larger grids repeatedly.
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
typedef unsigned long long DevicePtr;
typedef void *Handle;
#define GET(fn, ...) int (*fn)(__VA_ARGS__) = (int (*)(__VA_ARGS__))dlsym(lib,#fn); \
    if (!fn) { fprintf(stderr,"Missing %s\n", #fn); return 1; }
#define RUN(x) do { int rc=(x); if (rc) { fprintf(stderr,"%s failed with CUDA status %d\n",#x,rc); return 1; } } while(0)
static const char ptx[] =
    ".version 7.0\n.target sm_75\n.address_size 64\n"
    ".visible .entry square(.param .u64 out) {\n"
    " .reg .u32 idx, val, blk; .reg .u64 ptr, off;\n"
    " ld.param.u64 ptr, [out]; mov.u32 idx, %tid.x;\n"
    " mov.u32 blk, %ctaid.x; mad.lo.u32 idx, blk, 256, idx;\n"
    " mul.wide.u32 off, idx, 4; add.u64 ptr, ptr, off;\n"
    " mul.lo.u32 val, idx, idx; st.global.u32 [ptr], val; ret;\n}\n";
static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) { perror("clock_gettime"); exit(1); }
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
int main(int argc, char **argv) {
    char *end = NULL;
    long seconds = argc > 1 ? strtol(argv[1], &end, 10) : 0;
    if (argc > 2 || (argc == 2 && (*end || seconds < 1 || seconds > 600))) {
        fprintf(stderr, "Expected 1-600 seconds\n");
        return 2;
    }
    void *lib=dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    GET(cuInit, unsigned int)
    GET(cuDeviceGetCount, int *)
    GET(cuDeviceGet, int *, int)
    GET(cuDevicePrimaryCtxRetain, Handle *, int)
    GET(cuCtxSetCurrent, Handle)
    GET(cuCtxSynchronize, void)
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
    unsigned blocks = seconds ? 4096 : 1;
    unsigned count = blocks * 256;
    size_t bytes = count * sizeof(uint32_t);
    uint32_t *output = malloc(bytes);
    if (!output) { perror("malloc"); return 1; }
    DevicePtr ptr;
    RUN(cuInit(0));
    RUN(cuDeviceGetCount(&n));
    if (n!=1) { fprintf(stderr,"Expected one CUDA device, got %d\n",n); return 1; }
    RUN(cuDeviceGet(&dev,0));
    RUN(cuDevicePrimaryCtxRetain(&ctx,dev));
    RUN(cuCtxSetCurrent(ctx));
    RUN(cuModuleLoadData(&module,ptx));
    RUN(cuModuleGetFunction(&fn,module,"square"));
    RUN(cuMemAlloc_v2(&ptr,bytes));
    void *args[]={&ptr};
    double start = now(), elapsed;
    unsigned long launches = 0;
    do {
        for (unsigned i=0; i<(seconds ? 64u : 1u); i++) {
            RUN(cuLaunchKernel(fn,blocks,1,1,256,1,1,0,NULL,args,NULL));
            launches++;
        }
        RUN(cuCtxSynchronize());
        elapsed = now() - start;
    } while (elapsed < seconds);
    RUN(cuMemcpyDtoH_v2(output,ptr,bytes));
    for (unsigned i=0;i<count;i++) {
        if (output[i]!=i*i) { fprintf(stderr,"Mismatch at index %u\n",i); return 1; }
    }
    free(output);
    RUN(cuMemFree_v2(ptr));
    RUN(cuModuleUnload(module));
    RUN(cuDevicePrimaryCtxRelease_v2(dev));
    if (seconds)
        printf("PASS  %.3f s, %lu launches, %.1f launches/s, %u final squares verified (uint32).\n",
               elapsed, launches, launches/elapsed, count);
    else
        puts("PASS  One scheduled CUDA device. All 256 squares verified.");
    return 0;
}
