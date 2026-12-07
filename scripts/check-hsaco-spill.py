#!/usr/bin/env python3
"""Verify compiled AMDGPU HSACO code objects (raw ELF or __CLANG_OFFLOAD_BUNDLE__) have 0 B VGPR scratch spill."""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

def extract_elfs(path: str, tmpdir: str):
    data = open(path, "rb").read()
    if data[:4] == b"\x7fELF":
        return [(os.path.basename(path), path)]
    # Locate embedded AMDGPU ELFs inside __CLANG_OFFLOAD_BUNDLE__
    out = []
    idx = 0
    count = 0
    while True:
        pos = data.find(b"\x7fELF", idx)
        if pos < 0:
            break
        # Check e_machine == EM_AMDGPU (0x00E0 at offset 18 in ELF64 header)
        if pos + 64 <= len(data) and int.from_bytes(data[pos + 18:pos + 20], "little") == 0x00E0:
            # Determine ELF size from e_shoff + e_shentsize * e_shnum
            e_shoff = int.from_bytes(data[pos + 40:pos + 48], "little")
            e_shentsize = int.from_bytes(data[pos + 58:pos + 60], "little")
            e_shnum = int.from_bytes(data[pos + 60:pos + 62], "little")
            elf_len = e_shoff + e_shentsize * e_shnum
            if elf_len > 64 and pos + elf_len <= len(data):
                elf_file = os.path.join(tmpdir, f"{os.path.basename(path)}.{count}.elf")
                with open(elf_file, "wb") as f:
                    f.write(data[pos:pos + elf_len])
                out.append((f"{os.path.basename(path)}[elf{count}]", elf_file))
                count += 1
                idx = pos + elf_len
                continue
        idx = pos + 4
    return out

def inspect_elf(llvm_dir: str, elf_path: str):
    readobj = os.path.join(llvm_dir, "llvm-readobj")
    objdump = os.path.join(llvm_dir, "llvm-objdump")
    notes_out = subprocess.check_output([readobj, "--notes", elf_path], text=True, stderr=subprocess.STDOUT)
    dis_out = subprocess.check_output([objdump, "-d", elf_path], text=True, stderr=subprocess.STDOUT)

    kernels = []
    cur_name = None
    cur_scratch = 0
    cur_vgpr = 0
    cur_sgpr = 0
    for line in notes_out.splitlines():
        m_name = re.search(r"\.name:\s+(\S+)", line)
        if m_name:
            if cur_name is not None:
                kernels.append((cur_name, cur_scratch, cur_vgpr, cur_sgpr))
            cur_name = m_name.group(1)
            cur_scratch = 0
            cur_vgpr = 0
            cur_sgpr = 0
            continue
        m_scr = re.search(r"\.private_segment_fixed_size:\s+(\d+)", line)
        if m_scr:
            cur_scratch = int(m_scr.group(1))
        m_vgpr = re.search(r"\.vgpr_count:\s+(\d+)", line)
        if m_vgpr:
            cur_vgpr = int(m_vgpr.group(1))
        m_sgpr = re.search(r"\.sgpr_count:\s+(\d+)", line)
        if m_sgpr:
            cur_sgpr = int(m_sgpr.group(1))
    if cur_name is not None:
        kernels.append((cur_name, cur_scratch, cur_vgpr, cur_sgpr))

    scratch_instrs = len(re.findall(r"\bscratch_(load|store)_", dis_out))
    return kernels, scratch_instrs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hsaco_dir")
    ap.add_argument("--llvm-objdump", default="llvm-objdump")
    ap.add_argument("--allow-prefill-spill", action="store_true")
    args = ap.parse_args()

    llvm_dir = os.path.dirname(args.llvm_objdump) or "."
    files = sorted(glob.glob(os.path.join(args.hsaco_dir, "*.hsaco")))
    if not files:
        print(f"No .hsaco files found in {args.hsaco_dir}", file=sys.stderr)
        return 1

    failed = False
    with tempfile.TemporaryDirectory() as tmpdir:
        for path in files:
            elfs = extract_elfs(path, tmpdir)
            if not elfs:
                print(f"FAIL: no AMDGPU ELF found inside {path}", file=sys.stderr)
                failed = True
                continue
            for label, elf_path in elfs:
                kernels, scratch_instrs = inspect_elf(llvm_dir, elf_path)
                for name, scratch, vgpr, sgpr in kernels:
                    is_decode = any(k in name.lower() for k in ("gemv", "decode", "m1", "rmsnorm", "rope", "gdn", "verify", "swiglu", "geglu", "skinny"))
                    status = "OK"
                    if scratch > 0 and (is_decode or not args.allow_prefill_spill):
                        status = "FAIL(SPILL)"
                        failed = True
                    print(f"{label}::{name}: scratch={scratch}B vgpr={vgpr} sgpr={sgpr} -> {status}")
                if scratch_instrs > 0:
                    print(f"FAIL {label}: found {scratch_instrs} scratch_load/store instructions", file=sys.stderr)
                    failed = True
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
