"""Write runtime.cu: the HIP calls of crates/hip/src/sys.rs, exported with C
names over the inline functions HIP has for CUDA."""
import pathlib
import re
import sys

text = pathlib.Path("crates/hip/src/sys.rs").read_text()
calls = re.findall(r"pub fn (hip\w+)\(([^)]*)\)\s*->\s*([^;]+);", text)
# These differ: the version the build recorded, AMD-only hints and flags.
own = {
    "hipRuntimeGetVersion": "*a0 = HIP_VERSION; return hipSuccess;",
    "hipMemAdvise": "if (int(a2) == 100) return hipSuccess; return hipMemAdvise(a0, a1, int(a2) == 3 ? hipMemAdviseSetPreferredLocation : a2, a3);",
    "hipEventCreateWithFlags": "return hipEventCreateWithFlags(a0, a1 & 7u);",
}
# HIP has a template beside these, so their type is written out.
overloaded = {
    "hipMalloc": "void**, size_t",
    "hipMallocManaged": "void**, size_t, unsigned int",
    "hipMallocAsync": "void**, size_t, hipStream_t",
    "hipHostMalloc": "void**, size_t, unsigned int",
}
lines = ["#include <hip/hip_runtime.h>", "#include <utility>",
         "template <class R, class... A> R bk_ret(R (*)(A...));",
         "template <int I, class R, class... A> auto bk_arg(R (*)(A...)) -> std::tuple_element_t<I, std::tuple<A...>>;"]
lines.insert(1, "#include <tuple>")
for name, params, _ in calls:
    n = len([p for p in params.split(",") if p.strip()])
    f = f"static_cast<hipError_t (*)({overloaded[name]})>(&{name})" if name in overloaded else f"&{name}"
    args = ", ".join(f"decltype(bk_arg<{i}>({f})) a{i}" for i in range(n))
    body = own.get(name, f"return {name}({', '.join(f'a{i}' for i in range(n))});")
    lines.append(f'extern "C" auto bk_{name}({args}) -> decltype(bk_ret({f})) {{ {body} }}')
pathlib.Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
pathlib.Path(sys.argv[2]).write_text("".join(f"bk_{n} {n}\n" for n, _, _ in calls))
# Every hard-coded number and struct size must be NVIDIA's too.
HIP = {"HIP_SUCCESS": "hipSuccess", "HIP_ERROR_INVALID_VALUE": "hipErrorInvalidValue",
       "HIP_ERROR_NOT_MAPPED": "hipErrorNotMapped", "HIP_ERROR_NOT_READY": "hipErrorNotReady",
       "HIP_CPU_DEVICE_ID": "hipCpuDeviceId",
       "HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED": "hipDeviceAttributeVirtualMemoryManagementSupported"}
# Handled by the overrides above.
skip = {"HIP_MEM_ADVISE_SET_COARSE_GRAIN", "HIP_MEM_ADVISE_SET_PREFERRED_LOCATION", "HIP_EVENT_RELEASE_TO_SYSTEM"}
with open(sys.argv[1], "a") as out:
    for name, value in re.findall(r"pub const (HIP_\w+): *\w+ *= *([-0-9a-fA-Fx_]+);", text):
        if name in skip:
            continue
        hip = HIP.get(name) or "hip" + "".join(w.capitalize() for w in name[4:].split("_"))
        out.write(f'static_assert(static_cast<long long>({hip}) == {value.replace("_", "")}, "{name}");\n')
    for struct in ("MemLocation", "MemAllocationProp", "MemAccessDesc"):
        size = {"MemLocation": 8, "MemAllocationProp": 32, "MemAccessDesc": 12}[struct]
        out.write(f'static_assert(sizeof(hip{struct}) == {size}, "hip{struct}");\n')
print(len(calls), "calls")
