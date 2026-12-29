"""Write an NVIDIA copy of the kernels: translate.py OUT_DIR.

The AMD sources stay as they are. Each assembly statement is replaced by plain
code with the same result; one that has changed since is an error.
"""
import pathlib
import re
import sys

# File, start of the statement, its end, the replacement.
STATEMENTS = [
    ("prefill", 'asm volatile("s_waitcnt lgkmcnt(0)', ";", "__syncthreads();"),
    ("gdp_prefill", 'asm volatile("s_waitcnt lgkmcnt(0)', ";", "__syncthreads();"),
    ("prefill", 'asm("v_wmma_f32_16x16x16_f16', ";", "d = bk_wmma<BkF16>(a, b, v8f{});"),
    ("prefill", 'asm("v_add_f32_dpp', ";", "sum = bk_xor(send, kXor) + keep;"),
    ("prefill", 'asm("s_delay_alu instid0(VALU_DEP_1)\\n\\t"\n      "v_max_f32_dpp', ";", "y = fmaxf(bk_xor(x, N), x);"),
    ("prefill", 'asm("s_delay_alu instid0(VALU_DEP_1)\\n\\t"\n      "v_add_f32_dpp', ";", "y = bk_xor(x, N) + x;"),
    ("head_screen", 'asm("v_and_b32_e32', ";", "both = x & plane;\n  n += __popc(both);"),
    ("prefill", "static_cast<_Float16>(__ushort_as_half(w.s))", "", "__builtin_bit_cast(_Float16, w.s)"),
    # More shared memory than an NVIDIA block has (bk_big).
    ("prefill", "__shared__ __attribute__((aligned(16))) _Float16 lds[C::kLds]", ";", "auto& lds = bk_big<_Float16[C::kLds]>();"),
    ("prefill", "__shared__ __attribute__((aligned(16))) AttnLds<Split> L", ";", "auto& L = bk_big<AttnLds<Split>>();"),
    ("mega_batch", "__shared__ __align__(16) float lut[kR * kSlice * 128]", ";", "auto& lut = bk_big<float[kR * kSlice * 128]>();"),
    ("kernels", "__shared__ union {\n    std::uint32_t hist12[4096];", "} u;", """\
union Lists {
    std::uint32_t hist12[4096];
    struct {
      std::uint32_t lkey[kTopKList];
      std::int32_t lidx[kTopKList];
    } list;
  };
  Lists& u = bk_big<Lists>();"""),
    ("kernels", "__shared__ std::uint32_t scan[64];\n  __shared__ std::uint32_t lkey[kTopKList];\n  __shared__ std::int32_t lidx[kTopKList]", ";",
     "__shared__ std::uint32_t scan[64];\n  __shared__ std::uint32_t lkey[kTopKList];\n  auto& lidx = bk_big<std::int32_t[kTopKList]>();"),
    ("kernels", "__shared__ int scnt[kSplits];\n  __shared__ std::uint32_t lkey[kTopKList];\n  __shared__ std::int32_t lidx[kTopKList]", ";",
     "__shared__ int scnt[kSplits];\n  __shared__ std::uint32_t lkey[kTopKList];\n  auto& lidx = bk_big<std::int32_t[kTopKList]>();"),
    # The assembly of a stage, in its order of operations: fused products,
    # each dot over a lane's keys in order, then over the eight lanes.
    ("gdp_prefill", "unsigned keys = LdsAddr(", ': "memory", "scc");', """\
const auto dot = [&](int r, const float* k) {
    float x = 0.0f;
    for (int i = 0; i < 16; ++i) x = fmaf(s[16 * r + i], k[i], x);
    for (int b = 4; b; b >>= 1) x = bk_xor(x, b) + x;
    return x;
  };
  for (int d = 0; d < n; ++d) {
    float k[4][16], x[2];
    for (int a = 0; a < 4; ++a)
      for (int i = 0; i < 4; ++i)
        for (int c = 0; c < 4; ++c) k[a][4 * i + c] = in.kq[d][i][a * 8 + sub][c];
    for (int i = 0; i < 32; ++i) s[i] = s[i] * in.coef[d][3];
    for (int r = 0; r < 2; ++r) x[r] = dot(r, k[0]);
    for (int a = 0; a < 3; ++a)
      for (int r = 0; r < 2; ++r) {
        const float t = (in.v[d][a][row + r] - x[r]) * in.coef[d][a];
        for (int i = 0; i < 16; ++i) s[16 * r + i] = fmaf(k[a][i], t, s[16 * r + i]);
        x[r] = dot(r, k[a + 1]);
      }
    if (sub == 0) {
      float* o = reinterpret_cast<float*>(reinterpret_cast<char*>(out + static_cast<std::size_t>(d) * ldo) + column);
      o[0] = scale * x[0];
      o[1] = scale * x[1];
    }
  }"""),
]

out = pathlib.Path(sys.argv[1])
for d in ("crates/nemochonk/hip", "crates/nemochonk/kernels", "crates/nemochonk/vision"):
    for f in sorted(pathlib.Path(d).iterdir()):
        if f.suffix not in (".hip", ".hpp"):
            continue
        s = f.read_text()
        for name, start, end, new in STATEMENTS:
            if f.name != f"nemochonk_{name}.hip":
                continue
            if s.count(start) != 1:
                sys.exit(f"{f}: {s.count(start)} times: {start}")
            i = s.index(start)
            s = s[:i] + new + s[s.index(end, i + len(start)) + len(end):]
        # Empty statements only steer the AMD register allocator.
        s = re.sub(r'asm\s*(?:volatile\s*)?\(\s*""[^;]*\);', "(void)0;", s)
        # These name other memories on NVIDIA.
        s = re.sub(r"__attribute__\(\(address_space\([14]\)\)\)", "", s)
        if re.search(r"\basm\s*(volatile\s*)?\(", s):
            sys.exit(f"{f}: assembly without a translation")
        to = out / f
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(s)

# NemoChonk calls no BLAS; every entry reports hipErrorNotSupported.
shim = pathlib.Path("crates/hip/shim/blas.cpp")
names = sorted(set(re.findall(r"^std::int32_t (gufo_\w+)\(", shim.read_text(), re.M)))
to = out / shim
to.parent.mkdir(parents=True, exist_ok=True)
to.write_text("".join(f'extern "C" int {n}() {{ return 801; }}\n' for n in names))
