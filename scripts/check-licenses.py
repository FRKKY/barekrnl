#!/usr/bin/env python3
"""Verify workspace direct dep count <= 25 and permissive SPDX licenses across Cargo.lock."""
import json
import subprocess
import sys

ALLOWED = {
    "MIT",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "Zlib",
    "Unlicense",
    "Unicode-3.0",
    "Unicode-DFS-2016",
    "CDLA-Permissive-2.0",
}

def license_ok(expr: str) -> bool:
    if not expr:
        return False
    # Split OR / slash expressions first; at least one branch must be entirely allowed
    normalized = expr.replace("/", " OR ")
    for branch in normalized.split(" OR "):
        branch = branch.strip().strip("()")
        parts = [p.strip().strip("()") for p in branch.split(" AND ")]
        if all(p in ALLOWED for p in parts):
            return True
    return False

def main():
    meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1"], text=True))
    ws_ids = set(meta["workspace_members"])
    direct_deps = set()
    for pkg in meta["packages"]:
        if pkg["id"] in ws_ids:
            for dep in pkg["dependencies"]:
                if dep["kind"] in (None, "normal") and not dep["name"].startswith("barekrnl-"):
                    direct_deps.add(dep["name"])
    print(f"Direct external workspace deps ({len(direct_deps)}): {sorted(direct_deps)}")
    if len(direct_deps) > 25:
        print(f"FAIL: direct dep count {len(direct_deps)} > 25", file=sys.stderr)
        return 1

    bad = []
    for pkg in meta["packages"]:
        if pkg["id"] in ws_ids:
            continue
        lic = pkg.get("license") or ""
        if not license_ok(lic):
            bad.append((pkg["name"], pkg["version"], lic or pkg.get("license_file") or "UNKNOWN"))
    if bad:
        for name, ver, lic in bad:
            print(f"FAIL LICENSE: {name} {ver} -> {lic}", file=sys.stderr)
        return 1
    print(f"PASS: all {len(meta['packages'])} resolved packages satisfy permissive license allowlist.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
