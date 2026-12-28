//! The weights on the device (`WeightLoader`, `LoadBlock` and `CheckMoeFold`
//! in `nemochonk_engine.cpp`): lossless repacks of the GGUF's tensors, the
//! tensors of one file set in one allocation, in the C++ order.
//!
//! A [`Layout`] first places every tensor, then [`Layout::load`] reads the
//! files through a staging buffer and repacks on the device. What it places
//! are slots, offsets into the allocation; [`Arena`] gives their views.

use std::sync::Arc;

use barekrnl_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceSlice, DeviceTensor, F16, FileRange, FileUpload,
    MappedFile, Stream,
};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::error::{Error, Result, fail, launched};
use crate::weights::{
    BlockWeights, FfnLayers, GdpWeights, HcWeights, MixerWeights, MoeWeights, MqaWeights,
    MtpWeights, TensorRef, TrunkWeights,
};

/// Every slot starts on this many bytes (`kAlign`).
const ALIGN: usize = 256;
/// Most bytes one staging batch holds (`WeightLoader::kStaging`).
const STAGING: usize = 1 << 30;

/// A Q8 matrix of `n` rows of `k`: int8 rows `ldq` bytes apart and a binary16
/// scale per 32 weights (`hipk::Q8Matrix`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Q8Slot {
    qs: usize,
    d: usize,
    pub n: usize,
    pub k: usize,
    pub ldq: usize,
}

impl Q8Slot {
    /// The rows from `first` down as a matrix of their own: an output row's
    /// arithmetic does not depend on which rows a call computes.
    pub fn below(self, first: usize) -> Self {
        Self {
            qs: self.qs + first * self.ldq,
            d: self.d + first * (self.k / 32) * size_of::<F16>(),
            n: self.n - first,
            ..self
        }
    }
}

/// `len` F32 values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct F32Slot {
    at: usize,
    len: usize,
}

/// A dense matrix of `n` rows of `k`: BF16 when every value is one (the
/// released routers are BF16 widened to F32), else F32
/// (`hipk::DenseMatrix`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseSlot {
    at: usize,
    pub n: usize,
    pub k: usize,
    bf16: bool,
}

/// The repacked MXFP4 experts of one projection (`hipk::Mxfp4Experts`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpertSlot {
    qs: usize,
    e: usize,
    /// Of 16 weight bytes and one exponent.
    blocks: usize,
    /// `e` starts with the 2-bit packed exponents (`e2`).
    pub packed: bool,
    /// The scales keep the folded binary16 weights exact (`fold_up`,
    /// `fold_down`).
    pub fold: bool,
}

/// The hyper-connection mixers of a sub-layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hc {
    pub read: F32Slot,
    pub write: F32Slot,
    pub mix: F32Slot,
}

#[derive(Debug, Clone)]
pub(crate) struct Gdp {
    /// Its number among the trunk's GDP blocks (`gdp_ordinal`).
    pub ordinal: usize,
    /// `[q | k | v | gate | alpha | beta]`, one matrix.
    pub proj: Q8Slot,
    pub out: Q8Slot,
    pub conv: F32Slot,
    pub a: F32Slot,
    pub dt_bias: F32Slot,
    pub norm: F32Slot,
}

#[derive(Debug, Clone)]
pub(crate) struct Mqa {
    /// `[q | k | v | indexer k]`, one matrix ([`mqa_rows`]).
    pub proj: Q8Slot,
    pub out: Q8Slot,
    pub idx_q_b: Q8Slot,
    pub idx_k_norm: F32Slot,
    pub idx_k_norm_b: F32Slot,
    pub idx_q_norm: F32Slot,
    pub idx_q_norm_b: F32Slot,
    pub idx_proj: DenseSlot,
}

/// Where the parts of an attention projection row start (`Fused::kMqa*`).
pub(crate) mod mqa_rows {
    use barekrnl_nemochonk_kernels::sizes;

    pub const K: usize = sizes::Q;
    pub const V: usize = K + sizes::HEAD_DIM;
    pub const IDX_K: usize = V + sizes::HEAD_DIM;
    pub const ROWS: usize = IDX_K + sizes::INDEXER_DIM;
}

#[derive(Debug, Clone)]
pub(crate) enum Mixer {
    Gdp(Gdp),
    Mqa(Mqa),
}

#[derive(Debug, Clone)]
pub(crate) struct Moe {
    pub pre_exp_norm: F32Slot,
    pub router: DenseSlot,
    pub router_bias: F32Slot,
    pub latent_down: Q8Slot,
    pub latent_up: Q8Slot,
    pub routed_norm: F32Slot,
    pub up_exps: ExpertSlot,
    pub down_exps: ExpertSlot,
    pub shared: Relu2,
}

/// A squared-ReLU FFN: the dense blocks' and the shared expert.
#[derive(Debug, Clone)]
pub(crate) struct Relu2 {
    pub up: Q8Slot,
    pub down: Q8Slot,
    /// The column copy of `down`, with which decode skips zero inputs
    /// (`down_col`); the trunk's only.
    pub down_columns: Option<Columns>,
}

/// A Q8 matrix by columns (`hipk::ColQ8Matrix`).
#[derive(Clone)]
pub(crate) struct Columns {
    pub qs: DeviceTensor<u8>,
    pub d: DeviceTensor<F16>,
    pub n: usize,
    pub k: usize,
}

impl std::fmt::Debug for Columns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Columns")
            .field("bytes", &self.qs.len())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Layers {
    Dense(Relu2),
    Moe { hc_read: F32Slot, moe: Box<Moe> },
}

#[derive(Debug, Clone)]
pub(crate) struct Ffn {
    pub norm: F32Slot,
    pub hc: Hc,
    pub layers: Layers,
}

/// One trunk block (`DeviceBlock`).
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub attn_norm: F32Slot,
    pub hc: Hc,
    pub mixer: Mixer,
    pub ffn: Option<Ffn>,
}

impl Block {
    /// The stream weights and the norm of the routed experts' read, in a
    /// block that has them.
    pub fn moe_read(&self) -> Option<(F32Slot, F32Slot)> {
        match &self.ffn {
            Some(Ffn {
                layers: Layers::Moe { hc_read, moe },
                ..
            }) => Some((*hc_read, moe.pre_exp_norm)),
            _ => None,
        }
    }

    fn moe_mut(&mut self) -> Option<&mut Moe> {
        match &mut self.ffn {
            Some(Ffn {
                layers: Layers::Moe { moe, .. },
                ..
            }) => Some(moe),
            _ => None,
        }
    }

    fn relu2_mut(&mut self) -> Option<&mut Relu2> {
        match &mut self.ffn.as_mut()?.layers {
            Layers::Dense(ffn) => Some(ffn),
            Layers::Moe { moe, .. } => Some(&mut moe.shared),
        }
    }
}

/// What a tensor's staged bytes become.
enum Repack {
    /// The rows from `row` on of a Q8 matrix.
    Q8 {
        into: Q8Slot,
        row: usize,
        rows: usize,
    },
    /// By pairs of inputs, else chunk-major.
    Experts {
        into: ExpertSlot,
        n: usize,
        k: usize,
        pairs: bool,
    },
    Copy(F32Slot),
    /// BF16, if exact.
    Bf16(DenseSlot),
}

struct Load {
    shard: usize,
    offset: usize,
    bytes: usize,
    repack: Repack,
}

/// Places tensors in one allocation.
#[derive(Default)]
pub(crate) struct Layout {
    bytes: usize,
    loads: Vec<Load>,
    /// GDP blocks placed so far.
    gdp_blocks: usize,
}

fn columns(t: &TensorRef) -> usize {
    t.ne[0] as usize
}

fn rows(t: &TensorRef) -> usize {
    t.ne[1] as usize
}

impl Layout {
    fn take(&mut self, bytes: usize) -> usize {
        let at = self.bytes;
        self.bytes += bytes.next_multiple_of(ALIGN);
        at
    }

    fn load_later(&mut self, t: &TensorRef, repack: Repack) {
        self.loads.push(Load {
            shard: t.shard,
            offset: t.offset,
            bytes: t.size_bytes,
            repack,
        });
    }

    fn q8(&mut self, t: &TensorRef) -> Q8Slot {
        self.stacked(&[t])
    }

    /// One matrix of the rows of `parts`, in order.
    fn stacked(&mut self, parts: &[&TensorRef]) -> Q8Slot {
        let k = parts.first().map_or(0, |t| columns(t));
        let n = parts.iter().map(|t| rows(t)).sum();
        let ldq = sizes::q8_stride(k);
        let into = Q8Slot {
            qs: self.take(n * ldq),
            d: self.take(n * (k / 32) * size_of::<F16>()),
            n,
            k,
            ldq,
        };
        let mut row = 0;
        for t in parts {
            self.load_later(
                t,
                Repack::Q8 {
                    into,
                    row,
                    rows: rows(t),
                },
            );
            row += rows(t);
        }
        into
    }

    fn floats(&mut self, t: &TensorRef) -> F32Slot {
        let slot = F32Slot {
            at: self.take(t.size_bytes),
            len: t.elements() as usize,
        };
        self.load_later(t, Repack::Copy(slot));
        slot
    }

    fn dense(&mut self, t: &TensorRef) -> DenseSlot {
        let slot = DenseSlot {
            at: self.take(t.size_bytes),
            n: rows(t),
            k: columns(t),
            bf16: true,
        };
        self.load_later(t, Repack::Bf16(slot));
        slot
    }

    /// `pairs`: the down experts, of which decode reads only the pairs of
    /// nonzero inputs.
    fn experts(&mut self, t: &TensorRef, pairs: bool) -> ExpertSlot {
        let (n, k, experts) = (rows(t), columns(t), t.ne[2] as usize);
        let blocks = if pairs {
            sizes::mxfp4_pair_blocks(experts, n, k)
        } else {
            sizes::mxfp4_blocks(experts, n, k)
        };
        let into = ExpertSlot {
            qs: self.take(blocks * 16),
            e: self.take(blocks),
            blocks,
            packed: false,
            fold: false,
        };
        self.load_later(t, Repack::Experts { into, n, k, pairs });
        into
    }

    fn hc(&mut self, w: &HcWeights) -> Hc {
        Hc {
            read: self.floats(&w.read),
            write: self.floats(&w.write),
            mix: self.floats(&w.mix),
        }
    }

    fn gdp(&mut self, w: &GdpWeights) -> Gdp {
        self.gdp_blocks += 1;
        Gdp {
            ordinal: self.gdp_blocks - 1,
            proj: self.stacked(&[&w.q, &w.k, &w.v, &w.gate, &w.alpha, &w.beta]),
            out: self.q8(&w.out),
            conv: self.floats(&w.conv),
            a: self.floats(&w.a),
            dt_bias: self.floats(&w.dt_bias),
            norm: self.floats(&w.norm),
        }
    }

    fn mqa(&mut self, w: &MqaWeights) -> Mqa {
        Mqa {
            proj: self.stacked(&[&w.q, &w.k, &w.v, &w.idx_k]),
            out: self.q8(&w.out),
            idx_q_b: self.q8(&w.idx_q_b),
            idx_k_norm: self.floats(&w.idx_k_norm),
            idx_k_norm_b: self.floats(&w.idx_k_norm_b),
            idx_q_norm: self.floats(&w.idx_q_norm),
            idx_q_norm_b: self.floats(&w.idx_q_norm_b),
            idx_proj: self.dense(&w.idx_proj),
        }
    }

    fn moe(&mut self, w: &MoeWeights) -> Moe {
        Moe {
            pre_exp_norm: self.floats(&w.pre_exp_norm),
            router: self.dense(&w.router),
            router_bias: self.floats(&w.router_bias),
            latent_down: self.q8(&w.latent_down),
            latent_up: self.q8(&w.latent_up),
            routed_norm: self.floats(&w.routed_norm),
            up_exps: self.experts(&w.up_exps, false),
            down_exps: self.experts(&w.down_exps, true),
            shared: self.relu2(&w.up_shexp, &w.down_shexp),
        }
    }

    fn relu2(&mut self, up: &TensorRef, down: &TensorRef) -> Relu2 {
        Relu2 {
            up: self.q8(up),
            down: self.q8(down),
            down_columns: None,
        }
    }

    fn block(&mut self, w: &BlockWeights) -> Block {
        Block {
            attn_norm: self.floats(&w.attn_norm),
            hc: self.hc(&w.hc_attn),
            mixer: match &w.mixer {
                MixerWeights::Gdp(gdp) => Mixer::Gdp(self.gdp(gdp)),
                MixerWeights::Mqa(mqa) => Mixer::Mqa(self.mqa(mqa)),
            },
            ffn: w.ffn.as_ref().map(|ffn| Ffn {
                norm: self.floats(&ffn.norm),
                hc: self.hc(&ffn.hc),
                layers: match &ffn.layers {
                    FfnLayers::Dense { up, down } => Layers::Dense(self.relu2(up, down)),
                    FfnLayers::Moe { hc_read, moe } => Layers::Moe {
                        hc_read: self.floats(hc_read),
                        moe: Box::new(self.moe(moe)),
                    },
                },
            }),
        }
    }

    /// The loads in batches of at most [`STAGING`] staged bytes.
    fn batches(&self) -> Result<Vec<&[Load]>> {
        let mut batches = Vec::new();
        let (mut first, mut staged) = (0, 0);
        for (i, load) in self.loads.iter().enumerate() {
            let bytes = load.bytes.next_multiple_of(ALIGN);
            if bytes > STAGING {
                return fail("tensor larger than staging");
            }
            if staged + bytes > STAGING {
                batches.push(&self.loads[first..i]);
                (first, staged) = (i, 0);
            }
            staged += bytes;
        }
        batches.push(&self.loads[first..]);
        Ok(batches)
    }

    /// Reads and repacks every placed tensor from `files`; complete on
    /// return, the files' pages dropped from the process.
    fn load(self, stream: &Stream, files: &[Arc<MappedFile>]) -> Result<Filled> {
        // Weights the device heap cannot hold above its dispatch reserve go
        // to coarse-grain managed memory (`hip::WeightAllocator`).
        let fits = barekrnl_hip::device_memory().is_ok_and(|(free, _)| {
            barekrnl_hip::heap_fits_above_reserve(free as u64, (self.bytes + STAGING) as u64)
        });
        let alloc = |bytes| {
            let memory = if fits {
                stream.alloc_persistent::<u8>(bytes)
            } else {
                stream.alloc_managed_coarse::<u8>(bytes)
            };
            memory.map_err(|e| Error::Failed(format!("nemochonk: weights: {e}")))
        };
        let mut arena = alloc(self.bytes)?;
        let batches = self.batches()?;
        let staged = |batch: &[Load]| {
            batch
                .iter()
                .map(|load| load.bytes.next_multiple_of(ALIGN))
                .sum::<usize>()
        };
        let mut staging = alloc(batches.iter().map(|batch| staged(batch)).max().unwrap_or(0))?;
        let mut upload = FileUpload::new()?;
        let mut kept_f32 = Vec::new();
        for batch in batches {
            let mut ranges = Vec::with_capacity(batch.len());
            let mut at = 0;
            for load in batch {
                let Some(file) = files.get(load.shard) else {
                    return fail("a tensor of a file that is not open");
                };
                ranges.push(FileRange {
                    file,
                    offset: load.offset,
                    size: load.bytes,
                    at,
                });
                at += load.bytes.next_multiple_of(ALIGN);
            }
            upload.copy_ranges(&ranges, staging)?;
            staging = match upload.finish()?.pop() {
                Some(staging) => staging,
                None => return fail("weight upload lost its staging buffer"),
            };
            for (load, range) in batch.iter().zip(&ranges) {
                let raw = staging.slice(range.at..range.at + range.size);
                repack(stream, &load.repack, raw, &mut arena, &mut kept_f32)?;
            }
            // The next batch overwrites what these repacks read.
            stream.synchronize()?;
        }
        for file in files {
            file.release_pages();
        }
        Ok(Filled { arena, kept_f32 })
    }
}

/// The bytes `at..` of the arena as `len` values of `T`.
fn part<T: DeviceCopy>(
    arena: &mut DeviceBuffer<u8>,
    at: usize,
    len: usize,
) -> Result<barekrnl_hip::DeviceSliceMut<'_, T>> {
    arena
        .slice_mut(at..at + len * size_of::<T>())
        .cast::<T>()
        .ok_or_else(misaligned)
}

fn misaligned() -> Error {
    Error::Failed("nemochonk: misaligned weights".into())
}

fn typed<T: DeviceCopy>(raw: DeviceSlice<'_, u8>) -> Result<DeviceSlice<'_, T>> {
    raw.cast::<T>().ok_or_else(misaligned)
}

/// Launches what makes the device form of one staged tensor.
fn repack(
    stream: &Stream,
    repack: &Repack,
    raw: DeviceSlice<'_, u8>,
    arena: &mut DeviceBuffer<u8>,
    kept_f32: &mut Vec<usize>,
) -> Result<()> {
    match *repack {
        Repack::Q8 { into, row, rows } => {
            let part = into.below(row);
            let (qs, d) = (part.qs..part.qs + rows * part.ldq, rows * (part.k / 32));
            let ([], [qs, d]) = arena.views([], [qs, part.d..part.d + d * size_of::<F16>()]);
            let d = d.cast::<F16>().ok_or_else(misaligned)?;
            launched(k::repack_q8(
                stream,
                raw,
                qs,
                d,
                rows,
                part.k as u32,
                part.ldq as u32,
            ))
        }
        Repack::Experts {
            into,
            n,
            k: cols,
            pairs,
        } => {
            let ([], [qs, e]) = arena.views(
                [],
                [
                    into.qs..into.qs + into.blocks * 16,
                    into.e..into.e + into.blocks,
                ],
            );
            let (experts, n, cols) = (sizes::EXPERTS as u32, n as u32, cols as u32);
            launched(if pairs {
                k::repack_mxfp4_pairs(stream, raw, qs, e, experts, n, cols)
            } else {
                k::repack_mxfp4(stream, raw, qs, e, experts, n, cols)
            })
        }
        Repack::Copy(slot) => {
            Ok(stream.copy(raw, arena.slice_mut(slot.at..slot.at + slot.len * 4))?)
        }
        Repack::Bf16(slot) => {
            let len = slot.n * slot.k;
            let mut inexact = stream.alloc_persistent::<i32>(1)?;
            stream.fill_bytes(inexact.as_mut_slice(), 0)?;
            launched(k::to_bf16(
                stream,
                typed::<f32>(raw)?,
                part::<Bf16>(arena, slot.at, len)?,
                len,
                inexact.as_mut_slice(),
            ))?;
            let mut flag = [0];
            stream.download(inexact.as_slice(), &mut flag)?;
            if flag != [0] {
                stream.copy(raw, arena.slice_mut(slot.at..slot.at + len * 4))?;
                kept_f32.push(slot.at);
            }
            Ok(())
        }
    }
}

/// A loaded allocation before the last checks change it.
struct Filled {
    arena: DeviceBuffer<u8>,
    /// Dense matrices with values BF16 does not hold.
    kept_f32: Vec<usize>,
}

impl Filled {
    fn settle_dense(&self, slot: &mut DenseSlot) {
        slot.bf16 = !self.kept_f32.contains(&slot.at);
    }

    fn settle_mixer(&self, mixer: &mut Mixer) {
        if let Mixer::Mqa(mqa) = mixer {
            self.settle_dense(&mut mqa.idx_proj);
        }
    }

    /// Whether the expert scales allow the folded kernels, and packs the up
    /// experts' exponents if two bits hold them (`CheckMoeFold`).
    fn settle_moe(&mut self, stream: &Stream, moe: &mut Moe) -> Result<()> {
        self.settle_dense(&mut moe.router);
        let (up, down) = (&mut moe.up_exps, &mut moe.down_exps);
        up.fold = self.folds(stream, up, sizes::EXPERT_HIDDEN, sizes::LATENT, false)?;
        self.pack_exponents(stream, up)?;
        down.fold = self.folds(stream, down, sizes::LATENT, sizes::EXPERT_HIDDEN, true)?;
        Ok(())
    }

    /// `Mxfp4ScaleRange(...).FoldExact()`: no nonzero block's exponent lies
    /// outside its row's fold window.
    fn folds(
        &self,
        stream: &Stream,
        w: &ExpertSlot,
        n: usize,
        cols: usize,
        pairs: bool,
    ) -> Result<bool> {
        let mut range = stream.alloc_persistent::<i32>(5)?;
        stream.upload(&[255, 0, 255, 0, -255], range.as_mut_slice())?;
        launched(k::mxfp4_scale_range(
            stream,
            self.arena.slice(w.qs..w.qs + w.blocks * 16),
            self.arena.slice(w.e..w.e + w.blocks),
            sizes::EXPERTS as u32,
            n as u32,
            cols as u32,
            pairs,
            range.as_mut_slice(),
            if pairs { 0 } else { 16 },
        ))?;
        let mut host = [0; 5];
        stream.download(range.as_slice(), &mut host)?;
        let [.., excess] = host;
        Ok(excess <= 0)
    }

    /// `TryPackMxfp4E2`: the packed words replace the front of the exponents
    /// when every row's fit.
    fn pack_exponents(&mut self, stream: &Stream, w: &mut ExpertSlot) -> Result<()> {
        let words = sizes::EXPERTS * sizes::EXPERT_HIDDEN * 2;
        let mut packed = stream.alloc_persistent::<u32>(words)?;
        let mut ok = stream.alloc_persistent::<i32>(1)?;
        stream.upload(&[1], ok.as_mut_slice())?;
        launched(k::pack_mxfp4_e2(
            stream,
            self.arena.slice(w.qs..w.qs + w.blocks * 16),
            self.arena.slice(w.e..w.e + w.blocks),
            sizes::EXPERTS as u32,
            sizes::EXPERT_HIDDEN as u32,
            packed.as_mut_slice(),
            ok.as_mut_slice(),
        ))?;
        let mut fits = [0];
        stream.download(ok.as_slice(), &mut fits)?;
        if fits == [1] {
            stream.copy(packed.as_slice(), part::<u32>(&mut self.arena, w.e, words)?)?;
            w.packed = true;
        }
        Ok(())
    }

    fn freeze(self, stream: &Stream) -> Result<Arena> {
        Ok(Arena {
            bytes: self.arena.freeze(stream)?,
        })
    }
}

/// The weights of one file set.
pub(crate) struct Arena {
    bytes: DeviceTensor<u8>,
}

/// A Q8 matrix as launches take it.
#[derive(Clone, Copy)]
pub(crate) struct Q8<'a> {
    pub qs: DeviceSlice<'a, u8>,
    pub d: DeviceSlice<'a, F16>,
    pub n: usize,
    pub k: usize,
    pub ldq: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum DenseValues<'a> {
    Bf16(DeviceSlice<'a, Bf16>),
    F32(DeviceSlice<'a, f32>),
}

/// A dense matrix as launches take it.
#[derive(Clone, Copy)]
pub(crate) struct Dense<'a> {
    pub w: DenseValues<'a>,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Experts<'a> {
    pub qs: DeviceSlice<'a, u8>,
    pub e: DeviceSlice<'a, u8>,
    pub packed: bool,
    pub fold: bool,
}

impl Arena {
    fn view<T: DeviceCopy>(&self, at: usize, len: usize) -> Result<DeviceSlice<'_, T>> {
        typed(self.bytes.slice(at..at + len * size_of::<T>()))
    }

    pub fn q8(&self, w: Q8Slot) -> Result<Q8<'_>> {
        Ok(Q8 {
            qs: self.view(w.qs, w.n * w.ldq)?,
            d: self.view(w.d, w.n * (w.k / 32))?,
            n: w.n,
            k: w.k,
            ldq: w.ldq,
        })
    }

    pub fn floats(&self, w: F32Slot) -> Result<DeviceSlice<'_, f32>> {
        self.view(w.at, w.len)
    }

    pub fn dense(&self, w: DenseSlot) -> Result<Dense<'_>> {
        let len = w.n * w.k;
        let values = if w.bf16 {
            DenseValues::Bf16(self.view(w.at, len)?)
        } else {
            DenseValues::F32(self.view(w.at, len)?)
        };
        Ok(Dense {
            w: values,
            n: w.n,
            k: w.k,
        })
    }

    pub fn experts(&self, w: ExpertSlot) -> Result<Experts<'_>> {
        Ok(Experts {
            qs: self.view(w.qs, w.blocks * 16)?,
            e: self.view(w.e, w.blocks)?,
            packed: w.packed,
            fold: w.fold,
        })
    }
}

/// The trunk on the device.
pub(crate) struct Trunk {
    pub arena: Arena,
    pub blocks: Vec<Block>,
    pub token_embd: Q8Slot,
    pub output: Q8Slot,
    pub output_norm: F32Slot,
    pub hc_head_read: F32Slot,
    pub gdp_blocks: usize,
    /// Device bytes, the column copies included (`weight_bytes_`).
    pub bytes: usize,
}

impl Trunk {
    pub fn load(stream: &Stream, files: &[Arc<MappedFile>], w: &TrunkWeights) -> Result<Self> {
        let mut layout = Layout::default();
        let mut blocks: Vec<Block> = w.blocks.iter().map(|block| layout.block(block)).collect();
        let token_embd = layout.q8(&w.token_embd);
        let output = layout.q8(&w.output);
        let output_norm = layout.floats(&w.output_norm);
        let hc_head_read = layout.floats(&w.hc_head_read);
        let (mut bytes, gdp_blocks) = (layout.bytes, layout.gdp_blocks);
        let mut filled = layout.load(stream, files)?;
        for block in &mut blocks {
            filled.settle_mixer(&mut block.mixer);
            if let Some(moe) = block.moe_mut() {
                filled.settle_moe(stream, moe)?;
            }
        }
        let arena = filled.freeze(stream)?;
        for ffn in blocks.iter_mut().filter_map(Block::relu2_mut) {
            let (copy, size) = copy_columns(stream, arena.q8(ffn.down)?)?;
            ffn.down_columns = Some(copy);
            bytes += size;
        }
        Ok(Self {
            arena,
            blocks,
            token_embd,
            output,
            output_norm,
            hc_head_read,
            gdp_blocks,
            bytes,
        })
    }
}

/// The column copy of a down projection (`hipk::BuildColQ8`) and its bytes.
fn copy_columns(stream: &Stream, w: Q8<'_>) -> Result<(Columns, usize)> {
    let mut qs = stream.alloc_persistent::<u8>(w.n * w.k)?;
    let mut d = stream.alloc_persistent::<F16>(w.n * (w.k / 32))?;
    launched(k::build_col_q8(
        stream,
        w.qs,
        w.d,
        w.n as u32,
        w.k as u32,
        w.ldq as u32,
        qs.as_mut_slice(),
        d.as_mut_slice(),
    ))?;
    let bytes = qs.len() + d.len() * size_of::<F16>();
    let copy = Columns {
        qs: qs.freeze(stream)?,
        d: d.freeze(stream)?,
        n: w.n,
        k: w.k,
    };
    Ok((copy, bytes))
}

/// The MTP head's block on the device (`mtp_block_` and the `mtp_*`
/// weights): an attention and expert block without hyper-connections.
pub(crate) struct MtpBlock {
    pub arena: Arena,
    pub attn_norm: F32Slot,
    pub mqa: Mqa,
    pub ffn_norm: F32Slot,
    pub moe: Moe,
    pub eh_proj: Q8Slot,
    pub enorm: F32Slot,
    pub hnorm: F32Slot,
    pub head_norm: F32Slot,
    pub bytes: usize,
}

impl MtpBlock {
    pub fn load(stream: &Stream, files: &[Arc<MappedFile>], w: &MtpWeights) -> Result<Self> {
        let mut layout = Layout::default();
        let attn_norm = layout.floats(&w.attn_norm);
        let mut mqa = layout.mqa(&w.mqa);
        let ffn_norm = layout.floats(&w.ffn_norm);
        let mut moe = layout.moe(&w.moe);
        let eh_proj = layout.q8(&w.eh_proj);
        let enorm = layout.floats(&w.enorm);
        let hnorm = layout.floats(&w.hnorm);
        let head_norm = layout.floats(&w.shared_head_norm);
        let bytes = layout.bytes;
        let mut filled = layout.load(stream, files)?;
        filled.settle_dense(&mut mqa.idx_proj);
        filled.settle_moe(stream, &mut moe)?;
        Ok(Self {
            arena: filled.freeze(stream)?,
            attn_norm,
            mqa,
            ffn_norm,
            moe,
            eh_proj,
            enorm,
            hnorm,
            head_norm,
            bytes,
        })
    }
}
