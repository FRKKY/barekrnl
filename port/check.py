"""Compile every NemoChonk kernel file for NVIDIA and report the errors.

check.py CUDA_DIR DEPS_DIR: needs clang++-20, no GPU.
"""
import collections, json, pathlib, re, subprocess, sys

cuda, deps = map(pathlib.Path, sys.argv[1:3])
here = pathlib.Path(__file__).resolve().parent
flags = ["clang++-20", "-x", "cuda", f"--cuda-path={cuda}", "--offload-arch=sm_80", "-O2", "-std=c++20", "-ferror-limit=0", "-Wno-unknown-cuda-version", "-DENGINE_ENABLE_HIP=1",
         "-D__HIP_PLATFORM_NVIDIA__=1", f"-I{here}", "-idirafter", str(here / "stub"), f"-I{deps}/hipother/hipnv/include", f"-I{deps}/HIP/include",
         "-I.", "-include", "hip/hip_runtime.h", "-include", "bk_shim.hpp"]
tree = pathlib.Path("nvidia").resolve()
subprocess.run([sys.executable, str(here / "translate.py"), str(tree)], check=True)
kinds, report, failed = collections.Counter(), {}, 0
for d in ("crates/nemochonk/hip", "crates/nemochonk/kernels"):
    for f in sorted((tree / d).glob("*.hip")):
        # The device side down to assembly, the host side only checked.
        passes = (["--cuda-device-only", "-S", "-o", "/dev/null"], ["--cuda-host-only", "-fsyntax-only"])
        runs = [subprocess.run([*flags, *p, str(f)], capture_output=True, text=True, cwd=tree) for p in passes]
        log = "".join(r.stderr for r in runs)
        failed += any(r.returncode for r in runs)
        errors = list(dict.fromkeys(re.findall(r"^(\S+?:\d+):\d+: (?:fatal )?error: (.*)$", log, re.M)))
        errors += [("compiler:0", l) for l in log.splitlines() if re.match(r"(fatal )?error:|LLVM ERROR", l)]
        report[f.name] = [f"{a}: {b}" for a, b in errors]
        kinds.update(b[:150] for _, b in errors)
        print(len(errors), f.name, flush=True)
print("== kinds")
for k, n in kinds.most_common(60):
    print(n, k)
pathlib.Path("port-report.json").write_text(json.dumps(report, indent=1))
print("files that fail:", failed)
