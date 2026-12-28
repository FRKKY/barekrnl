// Which hipMemCreate property sets this device accepts.
#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
  int vmm = 0; hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
  size_t gran = 0; hipMemAllocationProp p = {};
  p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
  hipMemGetAllocationGranularity(&gran, &p, hipMemAllocationGranularityMinimum);
  printf("vmm %d granularity %zu\n", vmm, gran);
  for (int exp = 0; exp < 2; ++exp) {
    p.requestedHandleTypes = exp ? hipMemHandleTypePosixFileDescriptor : hipMemHandleTypeNone;
    hipMemGenericAllocationHandle_t h;
    hipError_t e = hipMemCreate(&h, 2 << 20, &p, 0);
    printf("exportable %d -> %d %s\n", exp, (int)e, hipGetErrorString(e));
    if (e == hipSuccess) hipMemRelease(h);
  }
  return 0;
}
