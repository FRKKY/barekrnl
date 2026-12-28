#!/usr/bin/env python3
"""Unpack pinned ROCm 10.1.0 packages, SHA-256 checked, without installing them.

Usage: fetch-rocm.py DOWNLOAD_DIR ROOT PACKAGE...
"""
import hashlib, re, subprocess, sys, urllib.request
dest, root = sys.argv[1:3]; want = sys.argv[3:]
base = "https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/"
get = lambda u: urllib.request.urlopen(u, timeout=60).read()
raw = get(base + "dists/stable/main/binary-amd64/Packages")
# The index itself must match the hash in the suite's Release file.
rel = get(base + "dists/stable/Release").decode()
h = hashlib.sha256(raw).hexdigest()
if not re.search(rf"^ {h}\s+{len(raw)}\s+main/binary-amd64/Packages$", rel, re.M): sys.exit("package index does not match Release")
P = {}
for para in raw.decode().split("\n\n"):
    f = dict(re.findall(r"^([A-Za-z0-9-]+): (.*)$", para, re.M))
    if "Package" in f and "10.1.0-3" in f.get("Version", ""): P[f["Package"]] = f
seen, q, outside = [], list(want), set()
while q:
    n = q.pop(0)
    if n in seen: continue
    if n not in P: sys.exit(f"not in index: {n}")
    seen.append(n)
    for alt in P[n].get("Depends", "").split(","):
        names = [re.sub(r"[\s(:].*", "", a.strip()) for a in alt.split("|") if a.strip()]
        hit = next((x for x in names if x in P), None)
        if hit: q.append(hit)
        elif names: outside.add(names[0])
print("packages", len(seen), "MB", round(sum(int(P[n]["Size"]) for n in seen) / 1e6)); print("from Ubuntu:", sorted(outside))
for n in seen:
    f = P[n]; out = f"{dest}/{n}.deb"
    subprocess.run(["curl", "-fsS", "--retry", "5", "-o", out, base + f["Filename"]], check=True)
    if hashlib.sha256(open(out, "rb").read()).hexdigest() != f["SHA256"]: sys.exit(f"SHA-256 mismatch: {n}")
    subprocess.run(["dpkg-deb", "-x", out, root], check=True)
    print("ok", n, f["Size"], flush=True)
