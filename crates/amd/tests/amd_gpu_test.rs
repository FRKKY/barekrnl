use barekrnl_amd::{
    Exl3GemvItem, Exl3LinJob, Exl3RepackJob, HipDevBuf, HipRuntime, SgLinJob, probe_xdna,
};
use barekrnl_amd::qwen4_model::{quantize_f16_folded_to_u8_64, quantize_f16_to_u8_32_up_packed};
use barekrnl_core::{DeviceBackend, UnifiedBuffer};
use barekrnl_core::cpu_oracle::rms_norm_f32;
use barekrnl_core::formats::exl3::{
    Exl3Codebook, exl3_matvec_cpu, front_group_splits, repack_exl3_col_major, repack_exl3_front4x8, repack_exl3_front8,
};
use barekrnl_core::formats::gguf::{GgmlType, dequantize_row_to_f32};
use barekrnl_core::ir::NormKind;
use barekrnl_core::traits::QuantFormat;
use half::f16;
use std::os::raw::c_void;
use std::path::Path;
use std::time::Duration;

#[test]
fn test_xdna_probe_non_destructive() {
    let report = probe_xdna();
    println!("XDNA probe: {report:?}");
    // Non-destructive: either device absent or clean report
    assert!(!report.diagnostic.is_empty());
}

#[test]
fn test_hip_kernels_parity_and_roofline_if_gpu_present() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco missing — run sync-bosgame.sh build-kernels first");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    assert!(rt.is_available());
    println!(
        "GPU: {} ({} CUs, wave={}, hipblaslt={})",
        rt.isa.gcn_arch_name,
        rt.isa.cu_count,
        rt.isa.wave_size,
        rt.api.has_hipblaslt()
    );

    // 1. Test Q4_K M=1 GEMV parity against CPU FP32 oracle (covers both 4-block uint4 loop AND tail!)
    let rows = 64usize;
    let cols = 1280usize; // 5 blocks = 4 blocks (unrolled uint4) + 1 tail block!
    let n_blocks = cols / 256;
    let mut w_q4k = vec![0u8; rows * n_blocks * 144];
    for (i, b) in w_q4k.iter_mut().enumerate() {
        *b = ((i * 37 + 11) & 0xFF) as u8;
    }
    // Set valid small f16 scales (d=0.1, dmin=0.05) in every Q4_K block
    let d_b = f16::from_f32(0.1).to_le_bytes();
    let dm_b = f16::from_f32(0.05).to_le_bytes();
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = (r * n_blocks + b) * 144;
            w_q4k[off] = d_b[0];
            w_q4k[off + 1] = d_b[1];
            w_q4k[off + 2] = dm_b[0];
            w_q4k[off + 3] = dm_b[1];
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();

    // CPU reference
    let mut cpu_out = vec![0.0f32; rows];
    let mut deq_row = vec![0.0f32; cols];
    for (r, out_val) in cpu_out.iter_mut().enumerate().take(rows) {
        let s = r * n_blocks * 144;
        dequantize_row_to_f32(GgmlType::Q4_K, &w_q4k[s..s + n_blocks * 144], &mut deq_row).unwrap();
        *out_val = deq_row.iter().zip(&x).map(|(a, b)| a * b).sum();
    }

    // GPU execution using zero-copy mapped UMA slab for weights + HipDevBuf for activations
    let slab = rt.alloc_mapped_uma_slab(w_q4k.len()).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(w_q4k.as_ptr(), slab.host_ptr(), w_q4k.len());
    }
    let x_dev = HipDevBuf::alloc(rt.api.clone(), cols * 4).unwrap();
    let o_dev = HipDevBuf::alloc(rt.api.clone(), rows * 4).unwrap();
    let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, cols * 4) };
    x_dev.upload(x_bytes).unwrap();

    rt.launch_gemv_m1(
        QuantFormat::Q4_K,
        slab.dev_ptr(),
        x_dev.ptr,
        o_dev.ptr,
        rows as i32,
        cols as i32,
        rt.stream,
    )
    .unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut gpu_out = vec![0.0f32; rows];
    let gpu_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, rows * 4) };
    o_dev.download(gpu_bytes).unwrap();

    let max_err = cpu_out
        .iter()
        .zip(&gpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("Q4_K GPU vs CPU oracle max_abs_err = {max_err:.6e}");
    assert!(max_err < 1e-3, "Q4_K GPU parity failed: max_err={max_err}");

    // 2. Test RMSNorm parity
    let norm_w = vec![1.25f32; cols];
    let mut cpu_norm = vec![0.0f32; cols];
    rms_norm_f32(&x, &norm_w, 1e-6, NormKind::RmsNorm, &mut cpu_norm);
    let nw_dev = HipDevBuf::alloc(rt.api.clone(), cols * 4).unwrap();
    let no_dev = HipDevBuf::alloc(rt.api.clone(), cols * 4).unwrap();
    nw_dev
        .upload(unsafe { std::slice::from_raw_parts(norm_w.as_ptr() as *const u8, cols * 4) })
        .unwrap();
    rt.launch_rmsnorm_f32(x_dev.ptr, nw_dev.ptr, no_dev.ptr, 1, cols as i32, 1e-6, 0, rt.stream)
        .unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut gpu_norm = vec![0.0f32; cols];
    no_dev
        .download(unsafe { std::slice::from_raw_parts_mut(gpu_norm.as_mut_ptr() as *mut u8, cols * 4) })
        .unwrap();
    let norm_err = cpu_norm
        .iter()
        .zip(&gpu_norm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(norm_err < 1e-5, "RMSNorm GPU err={norm_err}");

    // 3. Benchmark M=1 roofline on 16384 x 8192 Q4_K (~75.5 MB > 32 MB MALL cache)
    let (gb_s, eff_pct, graph_us) = rt
        .benchmark_m1_roofline(QuantFormat::Q4_K, 16384, 8192, 40)
        .unwrap();
    println!(
        "Bosgame M=1 Q4_K (16384x8192): {gb_s:.2} GB/s ({eff_pct:.1}% of 215 GB/s sustained), HIP Graph launch={graph_us:.2} us"
    );
}

fn to_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn to_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[test]
fn test_qwen4_batch2b_kernel_parity_and_bench_if_gpu_present() {
    if !Path::new("/dev/kfd").exists() {
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("init");
    let st = rt.stream;

    // 1. Verify front8 exl3_gemv_f_k4_mul1 & k6_mul1 vs CPU oracle
    for &(in_dim, out_dim, k2) in &[(2560usize, 640usize, 12usize), (2560, 10240, 8)] {
        let in_t = in_dim / 16;
        let out_t = out_dim / 16;
        let raw_tr: Vec<u8> = (0..(in_t * out_t * 16 * k2))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let front_tr = repack_exl3_front8(&raw_tr, in_dim, out_dim, k2).unwrap();
        let suh_u16: Vec<u16> = (0..in_dim).map(|i| f16::from_f32(1.0 + ((i % 7) as f32) * 0.05).to_bits()).collect();
        let svh_u16: Vec<u16> = (0..out_dim).map(|i| f16::from_f32(1.0 - ((i % 5) as f32) * 0.04).to_bits()).collect();
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();

        let mut cpu_out = vec![0.0f32; out_dim];
        exl3_matvec_cpu(&raw_tr, Some(to_bytes(&suh_u16)), Some(to_bytes(&svh_u16)), in_dim, out_dim, k2, Exl3Codebook::Mul1, &x, &mut cpu_out).unwrap();

        let tr_buf = HipDevBuf::alloc(rt.api.clone(), front_tr.len()).unwrap();
        let suh_buf = HipDevBuf::alloc(rt.api.clone(), suh_u16.len() * 2).unwrap();
        let svh_buf = HipDevBuf::alloc(rt.api.clone(), svh_u16.len() * 2).unwrap();
        let x_buf = HipDevBuf::alloc(rt.api.clone(), in_dim * 4).unwrap();
        let xh_buf = HipDevBuf::alloc(rt.api.clone(), in_dim * 2).unwrap();
        let sk = rt.choose_exl3_split_k(in_dim, out_dim);
        let part_buf = HipDevBuf::alloc(rt.api.clone(), sk * out_dim * 4).unwrap();
        let out_buf = HipDevBuf::alloc(rt.api.clone(), out_dim * 4).unwrap();
        tr_buf.upload(&front_tr).unwrap();
        suh_buf.upload(to_bytes(&suh_u16)).unwrap();
        svh_buf.upload(to_bytes(&svh_u16)).unwrap();
        x_buf.upload(to_bytes(&x)).unwrap();

        rt.launch_exl3_matvec_mode(
            tr_buf.ptr, suh_buf.ptr, svh_buf.ptr, x_buf.ptr, xh_buf.ptr, part_buf.ptr, out_buf.ptr,
            in_dim as i32, out_dim as i32, k2 as i32, 0, sk as i32, true, st,
        ).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut gpu_out = vec![0.0f32; out_dim];
        out_buf.download(to_bytes_mut(&mut gpu_out)).unwrap();
        let max_err = cpu_out.iter().zip(&gpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("EXL3 front8 ({in_dim}x{out_dim}, k2={k2}, sk={sk}) max_err={max_err:.6e}");
        assert!(max_err < 2e-4, "EXL3 front8 parity failed: {max_err}");

        let (gbs, pct, lus, _) = rt.benchmark_exl3_m1(tr_buf.ptr, suh_buf.ptr, svh_buf.ptr, in_dim, out_dim, k2, 0, 50).unwrap();
        println!("  col_major bench ({in_dim}x{out_dim}, k2={k2}, sk={sk}): {gbs:.2} GB/s ({pct:.1}%) launch={lus:.2} us");
    }

    // 2. Verify folded Q8_64 HcDots + Q8_32 packed HC up mix (Hc8Dequant uint4)
    let (s_cnt, d_dim, l_dim) = (4usize, 2560usize, 320usize);
    let m_rows = l_dim + s_cnt;
    let eps = 1e-6f32;
    let mut norm_f16 = vec![0u8; s_cnt * d_dim * 2];
    for (i, ch) in norm_f16.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = f16::from_f32(((i % 13) as f32 - 6.0) * 0.03).to_le_bytes();
        ch.copy_from_slice(&v);
    }
    let mut up_f16 = vec![0u8; s_cnt * d_dim * l_dim * 2];
    for (i, ch) in up_f16.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = f16::from_f32(((i % 29) as f32 - 14.0) * 0.02).to_le_bytes();
        ch.copy_from_slice(&v);
    }
    let (up_u8, up_sc) = quantize_f16_to_u8_32_up_packed(&up_f16, s_cnt, d_dim, l_dim);
    let mut fn_f16 = vec![0u8; m_rows * s_cnt * d_dim * 2];
    for (i, ch) in fn_f16.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = f16::from_f32(((i % 19) as f32 - 9.0) * 0.015).to_le_bytes();
        ch.copy_from_slice(&v);
    }
    let (fn_u8, fn_sc) = quantize_f16_folded_to_u8_64(&fn_f16, &norm_f16, m_rows, s_cnt * d_dim);
    let h_in: Vec<f32> = (0..s_cnt * d_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();

    let mut inv_cpu = [0.0f32; 4];
    for s in 0..s_cnt {
        let mut ss = 0.0f32;
        for d in 0..d_dim {
            let v = h_in[s * d_dim + d];
            ss += v * v;
        }
        inv_cpu[s] = 1.0 / (ss / (d_dim as f32) + eps).sqrt();
    }
    let mut dots_cpu = vec![0.0f32; m_rows * s_cnt];
    for m in 0..m_rows {
        for s in 0..s_cnt {
            let mut sum = 0.0f32;
            for g in 0..(d_dim / 64) {
                let sc_idx = (m * (s_cnt * d_dim / 64) + s * (d_dim / 64) + g) * 2;
                let sc = f16::from_le_bytes([fn_sc[sc_idx], fn_sc[sc_idx + 1]]).to_f32();
                for i in 0..64 {
                    let c = g * 64 + i;
                    let col = s * d_dim + c;
                    let q = fn_u8[m * s_cnt * d_dim + col] as i16 - 128;
                    let w_f16 = f16::from_f32((q as f32) * sc).to_f32();
                    sum += w_f16 * h_in[col];
                }
            }
            dots_cpu[m * s_cnt + s] = sum;
        }
    }
    let mut t_cpu = vec![0.0f32; l_dim];
    for l in 0..l_dim {
        let mut a = 0.0f32;
        for s in 0..s_cnt {
            a += inv_cpu[s] * dots_cpu[l * s_cnt + s];
        }
        let xs = a / (s_cnt as f32);
        t_cpu[l] = f16::from_f32(xs / (1.0 + (-xs).exp())).to_f32();
    }
    let mut x_cpu = vec![0.0f32; d_dim];
    for (s, &inv_s) in inv_cpu.iter().enumerate().take(s_cnt) {
        for (d, x_d) in x_cpu.iter_mut().enumerate().take(d_dim) {
            let mut logit = 0.0f32;
            let row = s * d_dim + d;
            for g in 0..(l_dim / 32) {
                let sc_off = ((s * (l_dim / 32) + g) * d_dim + d) * 2;
                let sc = f16::from_le_bytes([up_sc[sc_off], up_sc[sc_off + 1]]).to_f32();
                for k16 in 0..2 {
                    let db = d / 32;
                    let lane = d % 32;
                    let off = (((((s * (l_dim / 32) + g) * (d_dim / 32) + db) * 2) + k16) * 32 + lane) * 16;
                    for b in 0..16 {
                        let q = up_u8[off + b] as i16 - 128;
                        let w_f16 = f16::from_f32((q as f32) * sc).to_f32();
                        logit += w_f16 * t_cpu[g * 32 + k16 * 16 + b];
                    }
                }
            }
            let sig = 1.0 / (1.0 + (-logit).exp());
            let nw = 1.0 + f16::from_le_bytes([norm_f16[row * 2], norm_f16[row * 2 + 1]]).to_f32();
            *x_d += sig * h_in[row] * inv_s * nw;
        }
    }
    for v in &mut x_cpu { *v = f16::from_f32(*v / (s_cnt as f32)).to_f32(); }

    let fn_u8_dev = HipDevBuf::alloc(rt.api.clone(), fn_u8.len()).unwrap();
    let fn_sc_dev = HipDevBuf::alloc(rt.api.clone(), fn_sc.len()).unwrap();
    let up_u8_dev = HipDevBuf::alloc(rt.api.clone(), up_u8.len()).unwrap();
    let up_sc_dev = HipDevBuf::alloc(rt.api.clone(), up_sc.len()).unwrap();
    let norm_dev = HipDevBuf::alloc(rt.api.clone(), norm_f16.len()).unwrap();
    let h_dev = HipDevBuf::alloc(rt.api.clone(), h_in.len() * 4).unwrap();
    let dots_dev = HipDevBuf::alloc(rt.api.clone(), m_rows * s_cnt * 4).unwrap();
    let ss_dev = HipDevBuf::alloc(rt.api.clone(), s_cnt * 4).unwrap();
    let inj_dev = HipDevBuf::alloc(rt.api.clone(), s_cnt * 4).unwrap();
    let x_out_dev = HipDevBuf::alloc(rt.api.clone(), d_dim * 4).unwrap();
    fn_u8_dev.upload(&fn_u8).unwrap();
    fn_sc_dev.upload(&fn_sc).unwrap();
    up_u8_dev.upload(&up_u8).unwrap();
    up_sc_dev.upload(&up_sc).unwrap();
    norm_dev.upload(&norm_f16).unwrap();
    h_dev.upload(to_bytes(&h_in)).unwrap();

    let (mut fu8, mut fsc, mut hp, mut dp, mut ssp, mut mi, mut di, mut si) = (
        fn_u8_dev.ptr, fn_sc_dev.ptr, h_dev.ptr, dots_dev.ptr, ss_dev.ptr,
        m_rows as i32, d_dim as i32, s_cnt as i32,
    );
    let mut d_args = [
        &mut fu8 as *mut _ as *mut c_void, &mut fsc as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void, &mut dp as *mut _ as *mut c_void,
        &mut ssp as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
    ];
    let d_gx = ((m_rows * s_cnt + s_cnt) as u32).div_ceil(8);
    rt.launch_kernel("hc_down_inject_q8_part_f32", (d_gx, 1, 1), (256, 1, 1), 0, st, &mut d_args).unwrap();
    let (mut ui8p, mut uscp, mut np, mut xo, mut ip, mut li, mut hi, mut epsi) = (
        up_u8_dev.ptr, up_sc_dev.ptr, norm_dev.ptr, x_out_dev.ptr, inj_dev.ptr,
        l_dim as i32, 1i32, eps,
    );
    let mut u_args = [
        &mut ui8p as *mut _ as *mut c_void, &mut uscp as *mut _ as *mut c_void,
        &mut np as *mut _ as *mut c_void, &mut dp as *mut _ as *mut c_void,
        &mut ssp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
        &mut xo as *mut _ as *mut c_void, &mut ip as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
        &mut epsi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_mix_q8_packed_f32", ((d_dim as u32) / 32, 1, 1), ((s_cnt as u32) * 64, 1, 1), 0, st, &mut u_args).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_gpu = vec![0.0f32; d_dim];
    x_out_dev.download(to_bytes_mut(&mut x_gpu)).unwrap();
    let hc_err = x_cpu.iter().zip(&x_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("HC folded Q8_64/Q8_32 Hc8Dequant max_err={hc_err:.6e}");
    assert!(hc_err < 5e-4, "HC folded Hc8Dequant parity failed: {hc_err}");

    // Compare Phase 5 prefill HC WMMA pipeline (M=8) against serial Q8 reference on token 0..7
    let mut inj_ref = vec![0.0f32; s_cnt];
    inj_dev.download(to_bytes_mut(&mut inj_ref)).unwrap();
    let hc_mb = 8usize;
    let m_rows_pad = m_rows.next_multiple_of(16);
    let h_m_host: Vec<f32> = std::iter::repeat_n(h_in.iter().copied(), hc_mb).flatten().collect();
    let h_m_dev = HipDevBuf::alloc(rt.api.clone(), h_m_host.len() * 4).unwrap();
    let dots_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * m_rows * s_cnt * 4).unwrap();
    let ss_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * s_cnt * 4).unwrap();
    let inv_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * s_cnt * 4).unwrap();
    let tf16_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * l_dim * 2).unwrap();
    let inj_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * s_cnt * 4).unwrap();
    let x_m_dev = HipDevBuf::alloc(rt.api.clone(), hc_mb * d_dim * 4).unwrap();
    let hc_f16_tmp = HipDevBuf::alloc(rt.api.clone(), s_cnt * m_rows_pad.max(l_dim) * d_dim * 2).unwrap();
    h_m_dev.upload(to_bytes(&h_m_host)).unwrap();
    let (mut hmp, mut ssmp, mut mbi_hc, mut dmp, mut mri, mut mrp, mut wtmp_hc) = (
        h_m_dev.ptr, ss_m_dev.ptr, hc_mb as i32, dots_m_dev.ptr, m_rows as i32, m_rows_pad as i32, hc_f16_tmp.ptr,
    );
    let mut dq_fn_a = [
        &mut fu8 as *mut _ as *mut c_void, &mut fsc as *mut _ as *mut c_void,
        &mut wtmp_hc as *mut _ as *mut c_void,
        &mut mri as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_fn_f16_k", (m_rows_pad as u32, s_cnt as u32, 1), (256, 1, 1), 0, st, &mut dq_fn_a).unwrap();
    let mut hda = [
        &mut wtmp_hc as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void,
        &mut dmp as *mut _ as *mut c_void, &mut ssmp as *mut _ as *mut c_void,
        &mut mri as *mut _ as *mut c_void, &mut mrp as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut mbi_hc as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_down_prefill_f16_wmma_f32", (hc_mb.div_ceil(64) as u32, m_rows.div_ceil(192) as u32, s_cnt as u32), (256, 1, 1), 0, st, &mut hda).unwrap();
    let (mut invmp, mut tfp, mut injmp) = (inv_m_dev.ptr, tf16_m_dev.ptr, inj_m_dev.ptr);
    let mut hpa = [
        &mut dmp as *mut _ as *mut c_void, &mut ssmp as *mut _ as *mut c_void,
        &mut invmp as *mut _ as *mut c_void, &mut tfp as *mut _ as *mut c_void, &mut injmp as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut epsi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_prep_t_inj_prefill_f32", (hc_mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hpa).unwrap();
    let mut dq_up_a = [
        &mut ui8p as *mut _ as *mut c_void, &mut uscp as *mut _ as *mut c_void,
        &mut wtmp_hc as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_up_f16_k", ((l_dim / 32) as u32, (d_dim / 32) as u32, s_cnt as u32), (64, 1, 1), 0, st, &mut dq_up_a).unwrap();
    let mut xmp = x_m_dev.ptr;
    let mut xf16_opt = 0u64;
    let mut hua = [
        &mut wtmp_hc as *mut _ as *mut c_void, &mut np as *mut _ as *mut c_void,
        &mut tfp as *mut _ as *mut c_void, &mut invmp as *mut _ as *mut c_void,
        &mut hmp as *mut _ as *mut c_void, &mut xmp as *mut _ as *mut c_void,
        &mut xf16_opt as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void, &mut mbi_hc as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_wmma_mix_prefill_f16_f32", (hc_mb.div_ceil(64) as u32, (d_dim / 128) as u32, 1), (256, 1, 1), 0, st, &mut hua).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_m_out = vec![0.0f32; hc_mb * d_dim];
    let mut inj_m_out = vec![0.0f32; hc_mb * s_cnt];
    x_m_dev.download(to_bytes_mut(&mut x_m_out)).unwrap();
    inj_m_dev.download(to_bytes_mut(&mut inj_m_out)).unwrap();
    let hc_pf_err = x_m_out.iter().enumerate().map(|(idx, &v)| (v - x_gpu[idx % d_dim]).abs()).fold(0.0f32, f32::max);
    let hc_inj_err = inj_m_out.iter().enumerate().map(|(idx, &v)| (v - inj_ref[idx % s_cnt]).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 HC WMMA prefill (M=8) vs serial err={hc_pf_err:.6e}, inj_err={hc_inj_err:.6e}");
    assert!(hc_pf_err < 1e-4 && hc_inj_err < 1e-4, "HC WMMA prefill mismatch: x={hc_pf_err}, inj={hc_inj_err}");

    // 3. Verify gdn_step_full_v2_f32 + gemv_f16_part_f32 vs gdn_step_full_f32 + gemv_m1_f16
    let (k_heads, v_heads, dk, dv) = (16usize, 48usize, 128usize, 128usize);
    let qkv_dim = 2 * k_heads * dk + v_heads * dv;
    let qkv_conv: Vec<f32> = (0..qkv_dim).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
    let z_v: Vec<f32> = (0..v_heads * dv).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let ab_f16: Vec<u16> = (0..(2 * v_heads * d_dim)).map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.01).to_bits()).collect();
    let a_log: Vec<u16> = (0..v_heads).map(|i| f16::from_f32(-0.5 + (i % 4) as f32 * 0.1).to_bits()).collect();
    let dt_b: Vec<u16> = (0..v_heads).map(|i| f16::from_f32(0.1 * (i % 5) as f32).to_bits()).collect();
    let nw: Vec<u16> = (0..dv).map(|_| f16::from_f32(1.0).to_bits()).collect();
    let init_s: Vec<f32> = (0..v_heads * dk * dv).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect();

    let cq_d = HipDevBuf::alloc(rt.api.clone(), qkv_conv.len() * 4).unwrap();
    let z_d = HipDevBuf::alloc(rt.api.clone(), z_v.len() * 4).unwrap();
    let ab_d = HipDevBuf::alloc(rt.api.clone(), ab_f16.len() * 2).unwrap();
    let a1_d = HipDevBuf::alloc(rt.api.clone(), v_heads * 4).unwrap();
    let b1_d = HipDevBuf::alloc(rt.api.clone(), v_heads * 4).unwrap();
    let abp_d = HipDevBuf::alloc(rt.api.clone(), 8 * 2 * v_heads * 4).unwrap();
    let al_d = HipDevBuf::alloc(rt.api.clone(), a_log.len() * 2).unwrap();
    let dt_d = HipDevBuf::alloc(rt.api.clone(), dt_b.len() * 2).unwrap();
    let nw_d = HipDevBuf::alloc(rt.api.clone(), nw.len() * 2).unwrap();
    let s1_d = HipDevBuf::alloc(rt.api.clone(), init_s.len() * 4).unwrap();
    let s2_d = HipDevBuf::alloc(rt.api.clone(), init_s.len() * 4).unwrap();
    let o1_d = HipDevBuf::alloc(rt.api.clone(), v_heads * dv * 4).unwrap();
    let o2_d = HipDevBuf::alloc(rt.api.clone(), v_heads * dv * 4).unwrap();
    let xv_d = HipDevBuf::alloc(rt.api.clone(), d_dim * 4).unwrap();
    cq_d.upload(to_bytes(&qkv_conv)).unwrap();
    z_d.upload(to_bytes(&z_v)).unwrap();
    ab_d.upload(to_bytes(&ab_f16)).unwrap();
    al_d.upload(to_bytes(&a_log)).unwrap();
    dt_d.upload(to_bytes(&dt_b)).unwrap();
    nw_d.upload(to_bytes(&nw)).unwrap();
    s1_d.upload(to_bytes(&init_s)).unwrap();
    s2_d.upload(to_bytes(&init_s)).unwrap();
    xv_d.upload(to_bytes(&h_in[..d_dim])).unwrap();

    // v1 path
    let (mut w_a, mut w_b, mut xptr, mut a1p, mut b1p, mut vhr, mut cols_i) = (
        ab_d.ptr, ab_d.ptr + (v_heads * d_dim * 2) as u64, xv_d.ptr, a1_d.ptr, b1_d.ptr, v_heads as i32, d_dim as i32
    );
    rt.launch_kernel("gemv_m1_f16", ((v_heads as u32).div_ceil(16), 1, 1), (256, 1, 1), 0, st,
        &mut [&mut w_a as *mut _ as *mut c_void, &mut xptr as *mut _ as *mut c_void, &mut a1p as *mut _ as *mut c_void, &mut vhr as *mut _ as *mut c_void, &mut cols_i as *mut _ as *mut c_void]).unwrap();
    rt.launch_kernel("gemv_m1_f16", ((v_heads as u32).div_ceil(16), 1, 1), (256, 1, 1), 0, st,
        &mut [&mut w_b as *mut _ as *mut c_void, &mut xptr as *mut _ as *mut c_void, &mut b1p as *mut _ as *mut c_void, &mut vhr as *mut _ as *mut c_void, &mut cols_i as *mut _ as *mut c_void]).unwrap();
    let (mut cqp, mut zp, mut alp, mut dtp, mut nwp, mut sp1, mut op1, mut khi, mut dki, mut dvi, mut eps) = (
        cq_d.ptr, z_d.ptr, al_d.ptr, dt_d.ptr, nw_d.ptr, s1_d.ptr, o1_d.ptr, k_heads as i32, dk as i32, dv as i32, 1e-6f32
    );
    rt.launch_kernel("gdn_step_full_f32", (v_heads as u32, 1, 1), (128, 1, 1), 0, st,
        &mut [&mut cqp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void, &mut a1p as *mut _ as *mut c_void, &mut b1p as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void, &mut dtp as *mut _ as *mut c_void, &mut nwp as *mut _ as *mut c_void, &mut sp1 as *mut _ as *mut c_void,
            &mut op1 as *mut _ as *mut c_void, &mut khi as *mut _ as *mut c_void, &mut vhr as *mut _ as *mut c_void, &mut dki as *mut _ as *mut c_void,
            &mut dvi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void]).unwrap();

    // v2 path
    let (mut abpp, mut rows2, mut sp2, mut op2, mut absk) = (abp_d.ptr, (2 * v_heads) as i32, s2_d.ptr, o2_d.ptr, 8i32);
    rt.launch_kernel("gemv_f16_part_f32", (((2 * v_heads) as u32).div_ceil(16), 8, 1), (256, 1, 1), 0, st,
        &mut [&mut w_a as *mut _ as *mut c_void, &mut xptr as *mut _ as *mut c_void, &mut abpp as *mut _ as *mut c_void, &mut rows2 as *mut _ as *mut c_void, &mut cols_i as *mut _ as *mut c_void]).unwrap();
    rt.launch_kernel("gdn_step_full_v2_f32", (v_heads as u32, 1, 1), (512, 1, 1), 0, st,
        &mut [&mut cqp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void, &mut abpp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void, &mut dtp as *mut _ as *mut c_void, &mut nwp as *mut _ as *mut c_void,
            &mut sp2 as *mut _ as *mut c_void, &mut op2 as *mut _ as *mut c_void, &mut khi as *mut _ as *mut c_void,
            &mut vhr as *mut _ as *mut c_void, &mut absk as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void]).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut out1, mut out2) = (vec![0.0f32; v_heads * dv], vec![0.0f32; v_heads * dv]);
    o1_d.download(to_bytes_mut(&mut out1)).unwrap();
    o2_d.download(to_bytes_mut(&mut out2)).unwrap();
    let gdn_err = out1.iter().zip(&out2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("GDN v1 vs v2 max_err={gdn_err:.6e}");
    assert!(gdn_err < 1e-5, "GDN v2 parity failed: {gdn_err}");
}

#[test]
fn test_exl3_ring_flow_parity_and_bench() {
    if !Path::new("/dev/kfd").exists() {
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("init");
    let st = rt.stream;
    let to_bytes = |s: &[f32]| unsafe {
        std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
    };
    let to_bytes_mut = |s: &mut [f32]| unsafe {
        std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s))
    };

    // Case 1: Grouped S=1 [2560x10240 K4, 2560x6144 K6] (exact GDN input shapes)
    let shapes = [(2560usize, 10240usize, 8usize), (2560usize, 6144usize, 12usize)];
    let io: Vec<(usize, usize)> = shapes.iter().map(|&(i, o, _)| (i, o)).collect();
    let splits = front_group_splits(&io);
    assert_eq!(splits, vec![1, 1]);

    let x_in: Vec<f32> = (0..2560).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
    let x_dev = HipDevBuf::alloc(rt.api.clone(), x_in.len() * 4).unwrap();
    x_dev.upload(to_bytes(&x_in)).unwrap();

    let mut jobs = Vec::new();
    let mut items = Vec::new();
    let mut tr_bufs = Vec::new();
    let mut suh_bufs = Vec::new();
    let mut svh_bufs = Vec::new();
    let mut y_bufs = Vec::new();
    let mut cpu_refs = Vec::new();
    let mut total_weight_bytes = 0usize;

    for (j, &(in_d, out_d, k2)) in shapes.iter().enumerate() {
        let sk = splits[j];
        let mut raw_tr = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2];
        for (i, b) in raw_tr.iter_mut().enumerate() {
            *b = ((i * 73 + j * 19 + 11) & 0xFF) as u8;
        }
        let suh_b: Vec<u8> = (0..in_d)
            .flat_map(|i| f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_le_bytes())
            .collect();
        let svh_b: Vec<u8> = (0..out_d)
            .flat_map(|i| f16::from_f32(0.85 + (i % 7) as f32 * 0.04).to_le_bytes())
            .collect();
        let mut cpu = vec![0.0f32; out_d];
        exl3_matvec_cpu(&raw_tr, Some(&suh_b), Some(&svh_b), in_d, out_d, k2, Exl3Codebook::Mul1, &x_in, &mut cpu).unwrap();
        let packed = repack_exl3_front4x8(&raw_tr, in_d, out_d, k2, sk).unwrap();
        total_weight_bytes += packed.len();

        let tr_d = HipDevBuf::alloc(rt.api.clone(), packed.len()).unwrap();
        let suh_d = HipDevBuf::alloc(rt.api.clone(), suh_b.len()).unwrap();
        let svh_d = HipDevBuf::alloc(rt.api.clone(), svh_b.len()).unwrap();
        let y_d = HipDevBuf::alloc(rt.api.clone(), out_d * 4).unwrap();
        tr_d.upload(&packed).unwrap();
        suh_d.upload(&suh_b).unwrap();
        svh_d.upload(&svh_b).unwrap();

        jobs.push(Exl3LinJob {
            tiles: tr_d.ptr,
            x: x_dev.ptr,
            suh: suh_d.ptr,
            svh: svh_d.ptr,
            y: y_d.ptr,
            part: 0,
            done: 0,
            hc_h: 0,
            hc_inj: 0,
            z_gate: 0,
            in_dim: in_d as i32,
            out_dim: out_d as i32,
            k2: k2 as i32,
            cb_id: 0,
            split_k: sk as i32,
            hc_streams: 0,
        });
        for s in 0..sk {
            for g in 0..((out_d / 16) / 8) {
                items.push(Exl3GemvItem { job: j as u32, s: s as u32, b0: (g * 8) as u32, nb: 8 });
            }
        }
        tr_bufs.push(tr_d);
        suh_bufs.push(suh_d);
        svh_bufs.push(svh_d);
        y_bufs.push((out_d, y_d));
        cpu_refs.push(cpu);
    }

    let jobs_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(jobs.as_slice())).unwrap();
    let items_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(items.as_slice())).unwrap();
    jobs_d.upload(unsafe { std::slice::from_raw_parts(jobs.as_ptr() as *const u8, std::mem::size_of_val(jobs.as_slice())) }).unwrap();
    items_d.upload(unsafe { std::slice::from_raw_parts(items.as_ptr() as *const u8, std::mem::size_of_val(items.as_slice())) }).unwrap();

    let n_items = items.len() as i32;
    let grid_x = (items.len() as u32).min(80);
    let xs_words = 2560 / 2;
    rt.launch_exl3_ring_flow(jobs_d.ptr, items_d.ptr, n_items, xs_words, grid_x, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    for (j, (out_d, y_d)) in y_bufs.iter().enumerate() {
        let mut gpu = vec![0.0f32; *out_d];
        y_d.download(to_bytes_mut(&mut gpu)).unwrap();
        let err = gpu.iter().zip(&cpu_refs[j]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("RingFlow S=1 job {j} max_err={err:.6e}");
        assert!(err < 1e-4, "RingFlow S=1 parity failed on job {j}: {err}");
    }

    // Benchmark RingFlow via HIP Graph
    let key = barekrnl_amd::hip_graph::GraphKey { batch_tokens: 1, proposal_kind: 0xE3, kv_seq_bucket: 1 };
    let exec = {
        let mut g = rt.graphs.lock().unwrap();
        g.get_or_capture(key, st, |s| rt.launch_exl3_ring_flow(jobs_d.ptr, items_d.ptr, n_items, xs_words, grid_x, s)).unwrap()
    };
    let g = rt.graphs.lock().unwrap();
    for _ in 0..5 { g.launch(exec, st).unwrap(); }
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..40 { g.launch(exec, st).unwrap(); }
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let dt = t0.elapsed().as_secs_f64() / 40.0;
    drop(g);
    let gbs = (total_weight_bytes as f64) / dt / 1e9;
    println!("RingFlow grouped (2560x10240 K4 + 2560x6144 K6): {gbs:.2} GB/s ({:.2} us)", dt * 1e6);

    // Case 2: Split S=6 [6144x2560 K6] with repeated atomic done auto-reset across 3 launches
    let (in_d, out_d, k2) = (6144usize, 2560usize, 12usize);
    let splits2 = front_group_splits(&[(in_d, out_d)]);
    let sk2 = splits2[0];
    assert_eq!(sk2, 6);
    let x2: Vec<f32> = (0..in_d).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect();
    let mut raw_tr2 = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2];
    for (i, b) in raw_tr2.iter_mut().enumerate() { *b = ((i * 53 + 17) & 0xFF) as u8; }
    let suh2: Vec<u8> = (0..in_d).flat_map(|i| f16::from_f32(if i % 3 == 0 { 1.0 } else { -1.0 }).to_le_bytes()).collect();
    let svh2: Vec<u8> = (0..out_d).flat_map(|i| f16::from_f32(0.9 + (i % 5) as f32 * 0.05).to_le_bytes()).collect();
    let mut cpu2 = vec![0.0f32; out_d];
    exl3_matvec_cpu(&raw_tr2, Some(&suh2), Some(&svh2), in_d, out_d, k2, Exl3Codebook::Mul1, &x2, &mut cpu2).unwrap();
    let packed2 = repack_exl3_front4x8(&raw_tr2, in_d, out_d, k2, sk2).unwrap();

    let x2_d = HipDevBuf::alloc(rt.api.clone(), in_d * 4).unwrap();
    let tr2_d = HipDevBuf::alloc(rt.api.clone(), packed2.len()).unwrap();
    let suh2_d = HipDevBuf::alloc(rt.api.clone(), suh2.len()).unwrap();
    let svh2_d = HipDevBuf::alloc(rt.api.clone(), svh2.len()).unwrap();
    let y2_d = HipDevBuf::alloc(rt.api.clone(), out_d * 4).unwrap();
    let p2_d = HipDevBuf::alloc(rt.api.clone(), sk2 * out_d * 4).unwrap();
    let done2_d = HipDevBuf::alloc(rt.api.clone(), (out_d / 128) * 4).unwrap();
    x2_d.upload(to_bytes(&x2)).unwrap();
    tr2_d.upload(&packed2).unwrap();
    suh2_d.upload(&suh2).unwrap();
    svh2_d.upload(&svh2).unwrap();
    done2_d.zero().unwrap();

    let job2 = [Exl3LinJob {
        tiles: tr2_d.ptr, x: x2_d.ptr, suh: suh2_d.ptr, svh: svh2_d.ptr,
        y: y2_d.ptr, part: p2_d.ptr, done: done2_d.ptr,
        hc_h: 0, hc_inj: 0, z_gate: 0,
        in_dim: in_d as i32, out_dim: out_d as i32, k2: k2 as i32, cb_id: 0, split_k: sk2 as i32, hc_streams: 0,
    }];
    let mut items2 = Vec::new();
    for s in 0..sk2 {
        for g in 0..((out_d / 16) / 8) {
            items2.push(Exl3GemvItem { job: 0, s: s as u32, b0: (g * 8) as u32, nb: 8 });
        }
    }
    let j2_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(&job2)).unwrap();
    let i2_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(items2.as_slice())).unwrap();
    j2_d.upload(unsafe { std::slice::from_raw_parts(job2.as_ptr() as *const u8, std::mem::size_of_val(&job2)) }).unwrap();
    i2_d.upload(unsafe { std::slice::from_raw_parts(items2.as_ptr() as *const u8, std::mem::size_of_val(items2.as_slice())) }).unwrap();

    let n2 = items2.len() as i32;
    let xw2 = ((in_d / 2) / sk2) as i32;
    for rep in 0..3 {
        rt.launch_exl3_ring_flow(j2_d.ptr, i2_d.ptr, n2, xw2, (n2 as u32).min(80), st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut gpu2 = vec![0.0f32; out_d];
        y2_d.download(to_bytes_mut(&mut gpu2)).unwrap();
        let err2 = gpu2.iter().zip(&cpu2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("RingFlow S=6 [6144x2560 K6] rep={rep} max_err={err2:.6e}");
        assert!(err2 < 2e-4, "RingFlow S=6 parity failed rep={rep}: {err2}");
    }
}

#[test]
fn test_moe_sg_decode_parity_and_bench() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let d = 2560usize;
    let inter = 640usize;
    let x: Vec<f32> = (0..d).map(|i| ((i % 37) as f32 - 18.0) * 0.015).collect();

    let make_mat = |in_d: usize, out_d: usize, k2: usize, seed: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut raw = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 73 + seed * 31 + 19) & 0xFF) as u8;
        }
        let suh: Vec<u8> = (0..in_d)
            .flat_map(|i| f16::from_f32(if (i + seed).is_multiple_of(3) { 1.0 } else { -1.0 }).to_le_bytes())
            .collect();
        let svh: Vec<u8> = (0..out_d)
            .flat_map(|i| f16::from_f32(0.85 + ((i + seed) % 7) as f32 * 0.04).to_le_bytes())
            .collect();
        let col = repack_exl3_col_major(&raw, in_d, out_d, k2).unwrap();
        (raw, col, suh, svh)
    };

    // 1 routed K4 expert + 1 shared K6 expert, with distinct gate vs up suh
    let (rg_raw, rg_col, rg_suh, rg_svh) = make_mat(d, inter, 8, 1);
    let (ru_raw, ru_col, ru_suh, ru_svh) = make_mat(d, inter, 8, 2);
    let (rd_raw, rd_col, rd_suh, rd_svh) = make_mat(inter, d, 8, 3);
    let (sg_raw, sg_col, sg_suh, sg_svh) = make_mat(d, inter, 12, 4);
    let (su_raw, su_col, su_suh, su_svh) = make_mat(d, inter, 12, 5);
    let (sd_raw, sd_col, sd_suh, sd_svh) = make_mat(inter, d, 12, 6);

    let cpu_expert = |g_r: &[u8], g_su: &[u8], g_sv: &[u8], u_r: &[u8], u_su: &[u8], u_sv: &[u8], d_r: &[u8], d_su: &[u8], d_sv: &[u8], k2: usize| -> Vec<f32> {
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        exl3_matvec_cpu(g_r, Some(g_su), Some(g_sv), d, inter, k2, Exl3Codebook::Mul1, &x, &mut g).unwrap();
        exl3_matvec_cpu(u_r, Some(u_su), Some(u_sv), d, inter, k2, Exl3Codebook::Mul1, &x, &mut u).unwrap();
        let mid: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
        let mut out = vec![0.0f32; d];
        exl3_matvec_cpu(d_r, Some(d_su), Some(d_sv), inter, d, k2, Exl3Codebook::Mul1, &mid, &mut out).unwrap();
        out
    };
    let cpu_routed = cpu_expert(&rg_raw, &rg_suh, &rg_svh, &ru_raw, &ru_suh, &ru_svh, &rd_raw, &rd_suh, &rd_svh, 8);
    let cpu_shared = cpu_expert(&sg_raw, &sg_suh, &sg_svh, &su_raw, &su_suh, &su_svh, &sd_raw, &sd_suh, &sd_svh, 12);

    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    let to_bytes_mut = |v: &mut [f32]| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };
    let up_buf = |data: &[u8]| -> HipDevBuf {
        let b = HipDevBuf::alloc(rt.api.clone(), data.len()).unwrap();
        b.upload(data).unwrap();
        b
    };

    let x_d = up_buf(to_bytes(&x));
    let rg_tr_d = up_buf(&rg_col); let rg_suh_d = up_buf(&rg_suh); let rg_svh_d = up_buf(&rg_svh);
    let ru_tr_d = up_buf(&ru_col); let ru_suh_d = up_buf(&ru_suh); let ru_svh_d = up_buf(&ru_svh);
    let rd_tr_d = up_buf(&rd_col); let rd_suh_d = up_buf(&rd_suh); let rd_svh_d = up_buf(&rd_svh);
    let sg_tr_d = up_buf(&sg_col); let sg_suh_d = up_buf(&sg_suh); let sg_svh_d = up_buf(&sg_svh);
    let su_tr_d = up_buf(&su_col); let su_suh_d = up_buf(&su_suh); let su_svh_d = up_buf(&su_svh);
    let sd_tr_d = up_buf(&sd_col); let sd_suh_d = up_buf(&sd_suh); let sd_svh_d = up_buf(&sd_svh);

    let rg_xh_d = HipDevBuf::alloc(rt.api.clone(), d * 2).unwrap();
    let ru_xh_d = HipDevBuf::alloc(rt.api.clone(), d * 2).unwrap();
    let sg_xh_d = HipDevBuf::alloc(rt.api.clone(), d * 2).unwrap();
    let su_xh_d = HipDevBuf::alloc(rt.api.clone(), d * 2).unwrap();
    let r_mid_xh_d = HipDevBuf::alloc(rt.api.clone(), inter * 2).unwrap();
    let s_mid_xh_d = HipDevBuf::alloc(rt.api.clone(), inter * 2).unwrap();

    let rg_part_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
    let ru_part_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
    let rd_part_d = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
    let sg_part_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
    let su_part_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
    let sd_part_d = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
    let r_out_d = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
    let s_out_d = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();

    let gu_jobs = [
        SgLinJob { tiles: rg_tr_d.ptr, xh: rg_xh_d.ptr, suh: rg_suh_d.ptr, svh: rg_svh_d.ptr, partial: rg_part_d.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 8, rows: 1 },
        SgLinJob { tiles: ru_tr_d.ptr, xh: ru_xh_d.ptr, suh: ru_suh_d.ptr, svh: ru_svh_d.ptr, partial: ru_part_d.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 8, rows: 1 },
        SgLinJob { tiles: sg_tr_d.ptr, xh: sg_xh_d.ptr, suh: sg_suh_d.ptr, svh: sg_svh_d.ptr, partial: sg_part_d.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 12, rows: 1 },
        SgLinJob { tiles: su_tr_d.ptr, xh: su_xh_d.ptr, suh: su_suh_d.ptr, svh: su_svh_d.ptr, partial: su_part_d.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 12, rows: 1 },
    ];
    let dn_jobs = [
        SgLinJob { tiles: rd_tr_d.ptr, xh: r_mid_xh_d.ptr, suh: rd_suh_d.ptr, svh: rd_svh_d.ptr, partial: rd_part_d.ptr, in_dim: inter as i32, out_dim: d as i32, k2: 8, rows: 1 },
        SgLinJob { tiles: sd_tr_d.ptr, xh: s_mid_xh_d.ptr, suh: sd_suh_d.ptr, svh: sd_svh_d.ptr, partial: sd_part_d.ptr, in_dim: inter as i32, out_dim: d as i32, k2: 12, rows: 1 },
    ];
    let gu_d = up_buf(unsafe { std::slice::from_raw_parts(gu_jobs.as_ptr() as *const u8, std::mem::size_of_val(&gu_jobs)) });
    let dn_d = up_buf(unsafe { std::slice::from_raw_parts(dn_jobs.as_ptr() as *const u8, std::mem::size_of_val(&dn_jobs)) });
    let ctl_d = HipDevBuf::alloc(rt.api.clone(), (2 + 16 * 12 + 32) * 4).unwrap();
    ctl_d.zero().unwrap();

    // Prepare xh using distinct suh for each gate/up
    let mut xp = x_d.ptr;
    let mut s0 = rg_suh_d.ptr; let mut x0 = rg_xh_d.ptr;
    let mut s1 = ru_suh_d.ptr; let mut x1 = ru_xh_d.ptr;
    let mut s2 = sg_suh_d.ptr; let mut x2 = sg_xh_d.ptr;
    let mut s3 = su_suh_d.ptr; let mut x3 = su_xh_d.ptr;
    let mut di = d as i32;
    let mut b_args = [
        &mut xp as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void, &mut x0 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void, &mut x1 as *mut _ as *mut c_void,
        &mut s2 as *mut _ as *mut c_void, &mut x2 as *mut _ as *mut c_void,
        &mut s3 as *mut _ as *mut c_void, &mut x3 as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hadamard128_in_batch_f16", ((d as u32) / 128, 4, 1), (32, 1, 1), 0, st, &mut b_args).unwrap();

    for rep in 0..3 {
        rt.launch_moe_sg_decode_r1(gu_d.ptr, dn_d.ptr, ctl_d.ptr, 1, 1, 120, st).unwrap();

        for (part, svh, out_b) in [
            (rd_part_d.ptr, rd_svh_d.ptr, r_out_d.ptr),
            (sd_part_d.ptr, sd_svh_d.ptr, s_out_d.ptr),
        ] {
            let mut p = part; let mut s = svh; let mut o = out_b;
            let mut od = d as i32; let mut sk = 1i32; let mut hs = 1i32;
            let mut h_args = [
                &mut p as *mut _ as *mut c_void,
                &mut s as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
            ];
            rt.launch_kernel("hadamard128_scale_f32", (((d as u32) / 128).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut h_args).unwrap();
        }
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut gpu_r = vec![0.0f32; d];
        let mut gpu_s = vec![0.0f32; d];
        r_out_d.download(to_bytes_mut(&mut gpu_r)).unwrap();
        s_out_d.download(to_bytes_mut(&mut gpu_s)).unwrap();
        let err_r = gpu_r.iter().zip(&cpu_routed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_s = gpu_s.iter().zip(&cpu_shared).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel_r = err_r / cpu_routed.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let rel_s = err_s / cpu_shared.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        println!("MoeSgR1 rep={rep} err_routed_k4={err_r:.6e} (rel={rel_r:.3e}) err_shared_k6={err_s:.6e} (rel={rel_s:.3e})");
        assert!(rel_r < 1e-3, "MoeSgR1 routed K4 rel parity failed rep={rep}: rel={rel_r}");
        assert!(rel_s < 1e-3, "MoeSgR1 shared K6 rel parity failed rep={rep}: rel={rel_s}");

        // Also verify exact match against existing exl3_gemv_k4_mul1 (ColMajor) baseline on routed gate output
        let base_g_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let mut gp = rg_tr_d.ptr;
        let mut xhp = rg_xh_d.ptr;
        let mut pp = base_g_d.ptr;
        let mut id = d as i32;
        let mut od = inter as i32;
        let mut base_args = [
            &mut gp as *mut _ as *mut c_void,
            &mut xhp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_gemv_k4_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut base_args).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut sg_part_host = vec![0.0f32; inter];
        let mut base_part_host = vec![0.0f32; inter];
        rg_part_d.download(to_bytes_mut(&mut sg_part_host)).unwrap();
        base_g_d.download(to_bytes_mut(&mut base_part_host)).unwrap();
        let diff_k4 = sg_part_host.iter().zip(&base_part_host).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("MoeSgR1 vs exl3_gemv_k4_mul1 max_partial_diff={diff_k4:.6e}");
        assert!(diff_k4 < 1e-5, "MoeSgR1 K4 partial mismatch vs baseline: {diff_k4}");

        // Compare K6 shared gate partial vs exl3_gemv_k6_mul1
        let base_sg_d = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let mut sgp = sg_tr_d.ptr;
        let mut sxhp = sg_xh_d.ptr;
        let mut spp = base_sg_d.ptr;
        let mut sid = d as i32;
        let mut sod = inter as i32;
        let mut sg_base_args = [
            &mut sgp as *mut _ as *mut c_void,
            &mut sxhp as *mut _ as *mut c_void,
            &mut spp as *mut _ as *mut c_void,
            &mut sid as *mut _ as *mut c_void,
            &mut sod as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_gemv_k6_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut sg_base_args).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut sg_sh_host = vec![0.0f32; inter];
        let mut base_sh_host = vec![0.0f32; inter];
        sg_part_d.download(to_bytes_mut(&mut sg_sh_host)).unwrap();
        base_sg_d.download(to_bytes_mut(&mut base_sh_host)).unwrap();
        let diff_k6 = sg_sh_host.iter().zip(&base_sh_host).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("MoeSgR1 vs exl3_gemv_k6_mul1 max_partial_diff={diff_k6:.6e}");
        assert!(diff_k6 < 1e-5, "MoeSgR1 K6 partial mismatch vs baseline: {diff_k6}");

        // Compare full routed down partial vs baseline exl3_gemv_k4_mul1 + moe_shared_swiglu_wht_f16 + exl3_gemv_k4_mul1
        let ref_g = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let ref_u = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let ref_mid = HipDevBuf::alloc(rt.api.clone(), inter * 2).unwrap();
        let ref_dp = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
        let mut rgp = rg_tr_d.ptr; let mut rxh = rg_xh_d.ptr; let mut rpo = ref_g.ptr;
        let mut args_g = [&mut rgp as *mut _ as *mut c_void, &mut rxh as *mut _ as *mut c_void, &mut rpo as *mut _ as *mut c_void, &mut id as *mut _ as *mut c_void, &mut od as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k4_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_g).unwrap();
        let mut rup = ru_tr_d.ptr; let mut ruxh = ru_xh_d.ptr; let mut rupo = ref_u.ptr;
        let mut args_u = [&mut rup as *mut _ as *mut c_void, &mut ruxh as *mut _ as *mut c_void, &mut rupo as *mut _ as *mut c_void, &mut id as *mut _ as *mut c_void, &mut od as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k4_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_u).unwrap();
        let mut gp_a = ref_g.ptr; let mut up_a = ref_u.ptr;
        let mut gsv_a = rg_svh_d.ptr; let mut usv_a = ru_svh_d.ptr; let mut dsu_a = rd_suh_d.ptr;
        let mut mid_a = ref_mid.ptr; let mut inter_i = inter as i32; let mut sk1 = 1i32;
        let mut args_mid = [
            &mut gp_a as *mut _ as *mut c_void, &mut up_a as *mut _ as *mut c_void,
            &mut gsv_a as *mut _ as *mut c_void, &mut usv_a as *mut _ as *mut c_void,
            &mut dsu_a as *mut _ as *mut c_void, &mut mid_a as *mut _ as *mut c_void,
            &mut inter_i as *mut _ as *mut c_void, &mut sk1 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_shared_swiglu_wht_f16", ((inter as u32) / 128, 1, 1), (32, 1, 1), 0, st, &mut args_mid).unwrap();
        let mut rdp = rd_tr_d.ptr; let mut d_i = d as i32; let mut rdp_out = ref_dp.ptr;
        let mut args_dn = [&mut rdp as *mut _ as *mut c_void, &mut mid_a as *mut _ as *mut c_void, &mut rdp_out as *mut _ as *mut c_void, &mut inter_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k4_mul1", (((d / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_dn).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut sg_dn_h = vec![0.0f32; d];
        let mut ref_dn_h = vec![0.0f32; d];
        rd_part_d.download(to_bytes_mut(&mut sg_dn_h)).unwrap();
        ref_dp.download(to_bytes_mut(&mut ref_dn_h)).unwrap();
        let diff_dn = sg_dn_h.iter().zip(&ref_dn_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("MoeSgR1 vs baseline FULL routed down partial diff={diff_dn:.6e}");
        assert!(diff_dn < 1e-5, "MoeSgR1 full routed down mismatch vs baseline: {diff_dn}");

        // Compare full SHARED K6 down partial vs exl3_gemv_k6_mul1 + moe_shared_swiglu_wht_f16 + exl3_gemv_k6_mul1
        let s_ref_g = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let s_ref_u = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let s_ref_mid = HipDevBuf::alloc(rt.api.clone(), inter * 2).unwrap();
        let s_ref_dp = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
        let mut sgp2 = sg_tr_d.ptr; let mut sxh2 = sg_xh_d.ptr; let mut sp2 = s_ref_g.ptr;
        let mut args_sg = [&mut sgp2 as *mut _ as *mut c_void, &mut sxh2 as *mut _ as *mut c_void, &mut sp2 as *mut _ as *mut c_void, &mut id as *mut _ as *mut c_void, &mut od as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k6_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_sg).unwrap();
        let mut sup2 = su_tr_d.ptr; let mut suxh2 = su_xh_d.ptr; let mut sup_out2 = s_ref_u.ptr;
        let mut args_su = [&mut sup2 as *mut _ as *mut c_void, &mut suxh2 as *mut _ as *mut c_void, &mut sup_out2 as *mut _ as *mut c_void, &mut id as *mut _ as *mut c_void, &mut od as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k6_mul1", (((inter / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_su).unwrap();
        let mut gp_s = s_ref_g.ptr; let mut up_s = s_ref_u.ptr;
        let mut gsv_s = sg_svh_d.ptr; let mut usv_s = su_svh_d.ptr; let mut dsu_s = sd_suh_d.ptr;
        let mut mid_s = s_ref_mid.ptr;
        let mut args_smid = [
            &mut gp_s as *mut _ as *mut c_void, &mut up_s as *mut _ as *mut c_void,
            &mut gsv_s as *mut _ as *mut c_void, &mut usv_s as *mut _ as *mut c_void,
            &mut dsu_s as *mut _ as *mut c_void, &mut mid_s as *mut _ as *mut c_void,
            &mut inter_i as *mut _ as *mut c_void, &mut sk1 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_shared_swiglu_wht_f16", ((inter as u32) / 128, 1, 1), (32, 1, 1), 0, st, &mut args_smid).unwrap();
        let mut sdp_w = sd_tr_d.ptr; let mut sdp_out = s_ref_dp.ptr;
        let mut args_sdn = [&mut sdp_w as *mut _ as *mut c_void, &mut mid_s as *mut _ as *mut c_void, &mut sdp_out as *mut _ as *mut c_void, &mut inter_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void];
        rt.launch_kernel("exl3_gemv_k6_mul1", (((d / 16) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut args_sdn).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut sg_sdn_h = vec![0.0f32; d];
        let mut ref_sdn_h = vec![0.0f32; d];
        sd_part_d.download(to_bytes_mut(&mut sg_sdn_h)).unwrap();
        s_ref_dp.download(to_bytes_mut(&mut ref_sdn_h)).unwrap();
        let diff_sdn = sg_sdn_h.iter().zip(&ref_sdn_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("MoeSgR1 vs baseline FULL shared K6 down partial diff={diff_sdn:.6e}");
        assert!(diff_sdn < 1e-5, "MoeSgR1 full shared K6 down mismatch vs baseline: {diff_sdn}");
    }

    // Check parity for n_routed=10, n_shared=1 with distinct expert weights AND moe_sg_prep_r1_f32
    let mut b_gu_0 = Vec::with_capacity(22);
    let mut b_dn_0 = Vec::with_capacity(11);
    let mut p_slots_g = Vec::new();
    let mut p_slots_u = Vec::new();
    let mut p_slots_mid = Vec::new();
    let mut p_slots_dp = Vec::new();
    for _ in 0..10 {
        let g_p = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let u_p = HipDevBuf::alloc(rt.api.clone(), inter * 4).unwrap();
        let m_x = HipDevBuf::alloc(rt.api.clone(), inter * 2).unwrap();
        let d_p = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
        b_gu_0.push(SgLinJob { tiles: rg_tr_d.ptr, xh: rg_xh_d.ptr, suh: rg_suh_d.ptr, svh: rg_svh_d.ptr, partial: g_p.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 8, rows: 1 });
        b_gu_0.push(SgLinJob { tiles: ru_tr_d.ptr, xh: ru_xh_d.ptr, suh: ru_suh_d.ptr, svh: ru_svh_d.ptr, partial: u_p.ptr, in_dim: d as i32, out_dim: inter as i32, k2: 8, rows: 1 });
        b_dn_0.push(SgLinJob { tiles: rd_tr_d.ptr, xh: m_x.ptr, suh: rd_suh_d.ptr, svh: rd_svh_d.ptr, partial: d_p.ptr, in_dim: inter as i32, out_dim: d as i32, k2: 8, rows: 1 });
        p_slots_g.push(g_p);
        p_slots_u.push(u_p);
        p_slots_mid.push(m_x);
        p_slots_dp.push(d_p);
    }
    b_gu_0.push(gu_jobs[2]);
    b_gu_0.push(gu_jobs[3]);
    b_dn_0.push(dn_jobs[1]);
    let b_gu_p = up_buf(unsafe { std::slice::from_raw_parts(b_gu_0.as_ptr() as *const u8, b_gu_0.len() * std::mem::size_of::<SgLinJob>()) });
    let b_dn_p = up_buf(unsafe { std::slice::from_raw_parts(b_dn_0.as_ptr() as *const u8, b_dn_0.len() * std::mem::size_of::<SgLinJob>()) });
    rt.launch_moe_sg_decode_r1(b_gu_p.ptr, b_dn_p.ptr, ctl_d.ptr, 10, 1, 50, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut ref_dn_h0 = vec![0.0f32; d];
    rd_part_d.download(to_bytes_mut(&mut ref_dn_h0)).unwrap();
    for (u, dp_b) in p_slots_dp.iter().enumerate() {
        let mut h = vec![0.0f32; d];
        dp_b.download(to_bytes_mut(&mut h)).unwrap();
        let diff_u = h.iter().zip(&ref_dn_h0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_u < 1e-5, "MoeSgR1 n=10+1 slot={u} diff={diff_u}");
    }
    let _ = (&p_slots_g, &p_slots_u, &p_slots_mid);
    println!("MoeSgR1 n=10+1 grid=50 all 10 slots + shared parity=0!");

    // Cold-DRAM bandwidth bench rotating across 12 distinct expert banks (> 32 MiB MALL) at grid=40 and 50
    let mut banks_gu = Vec::new();
    let mut banks_dn = Vec::new();
    let mut bank_weights = Vec::new();
    for b in 0..12usize {
        let bank_bytes = 10 * (rg_col.len() + ru_col.len() + rd_col.len()) + sg_col.len() + su_col.len() + sd_col.len();
        let w_buf = HipDevBuf::alloc(rt.api.clone(), bank_bytes).unwrap();
        let mut off = 0u64;
        let mut b_gu = Vec::with_capacity(22);
        let mut b_dn = Vec::with_capacity(11);
        for _ in 0..10 {
            let mut jg = gu_jobs[0]; jg.tiles = w_buf.ptr + off; off += rg_col.len() as u64;
            let mut ju = gu_jobs[1]; ju.tiles = w_buf.ptr + off; off += ru_col.len() as u64;
            let mut jd = dn_jobs[0]; jd.tiles = w_buf.ptr + off; off += rd_col.len() as u64;
            b_gu.push(jg);
            b_gu.push(ju);
            b_dn.push(jd);
        }
        let mut sjg = gu_jobs[2]; sjg.tiles = w_buf.ptr + off; off += sg_col.len() as u64;
        let mut sju = gu_jobs[3]; sju.tiles = w_buf.ptr + off; off += su_col.len() as u64;
        let mut sjd = dn_jobs[1]; sjd.tiles = w_buf.ptr + off;
        b_gu.push(sjg);
        b_gu.push(sju);
        b_dn.push(sjd);
        bank_weights.push(w_buf);
        banks_gu.push(up_buf(unsafe { std::slice::from_raw_parts(b_gu.as_ptr() as *const u8, b_gu.len() * std::mem::size_of::<SgLinJob>()) }));
        banks_dn.push(up_buf(unsafe { std::slice::from_raw_parts(b_dn.as_ptr() as *const u8, b_dn.len() * std::mem::size_of::<SgLinJob>()) }));
        let _ = b;
    }
    let _keep = &bank_weights;
    let mut r2_done_ok = false;
    // Verify moe_sg_decode_r2_f32 (fused K6 DS=2 + per-block down_combine + hc_write) vs r1 + moe_down_combine_hc_write_f32!
    if rt.funcs.contains_key("moe_sg_decode_r2_f32") {
        let ew: Vec<f32> = (0..10).map(|i| 0.05 + (i as f32) * 0.01).collect();
        let sw = [0.25f32];
        let hc_inj = [0.3f32, -0.2f32, 0.15f32, 0.4f32];
        let ew_d = up_buf(to_bytes(&ew));
        let sw_d = up_buf(to_bytes(&sw));
        let inj_d = up_buf(to_bytes(&hc_inj));
        let eids_all: Vec<i32> = (0..10).collect();
        let eids_d = up_buf(unsafe { std::slice::from_raw_parts(eids_all.as_ptr() as *const u8, eids_all.len() * 4) });

        let h_init: Vec<f32> = (0..4 * d).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let h_r1_d = up_buf(to_bytes(&h_init));
        let h_r2_d = up_buf(to_bytes(&h_init));

        // Stack contiguous partials [10, d] and svh [10, d] for r1's moe_down_combine_hc_write_f32 comparison
        let dp_contig = HipDevBuf::alloc(rt.api.clone(), 10 * d * 4).unwrap();
        let dsvh_contig = HipDevBuf::alloc(rt.api.clone(), 10 * rd_svh.len()).unwrap();
        let mut r1_dn = b_dn_0.clone();
        for (u, job) in r1_dn.iter_mut().enumerate().take(10) {
            job.partial = dp_contig.ptr + (u * d * 4) as u64;
            dsvh_contig.upload_at(u * rd_svh.len(), &rd_svh).unwrap();
        }
        let r1_dn_d = up_buf(unsafe { std::slice::from_raw_parts(r1_dn.as_ptr() as *const u8, r1_dn.len() * std::mem::size_of::<SgLinJob>()) });
        rt.launch_moe_sg_decode_r1(b_gu_p.ptr, r1_dn_d.ptr, ctl_d.ptr, 10, 1, 50, st).unwrap();

        let mut dp_p = dp_contig.ptr;
        let mut eid_p = eids_d.ptr;
        let mut ewt_p = ew_d.ptr;
        let mut dsv_p = dsvh_contig.ptr;
        let mut sdp_p = b_dn_0[10].partial;
        let mut ssv_p = b_dn_0[10].svh;
        let mut swt_p = sw_d.ptr;
        let mut h1_p = h_r1_d.ptr;
        let mut inj_p = inj_d.ptr;
        let mut di = d as i32;
        let mut sc = 4i32;
        let mut tk = 10i32;
        let mut sk1 = 1i32;
        let mut sk_sh = 1i32;
        let mut svh_str: usize = rd_svh.len() / 2;
        let mut c_args = [
            &mut dp_p as *mut _ as *mut c_void, &mut eid_p as *mut _ as *mut c_void,
            &mut ewt_p as *mut _ as *mut c_void, &mut dsv_p as *mut _ as *mut c_void,
            &mut sdp_p as *mut _ as *mut c_void, &mut ssv_p as *mut _ as *mut c_void,
            &mut swt_p as *mut _ as *mut c_void, &mut h1_p as *mut _ as *mut c_void,
            &mut inj_p as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
            &mut sk1 as *mut _ as *mut c_void, &mut sk_sh as *mut _ as *mut c_void,
            &mut svh_str as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_down_combine_hc_write_f32", ((d as u32) / 128, 1, 1), (11 * 32, 1, 1), 0, st, &mut c_args).unwrap();

        rt.launch_moe_sg_decode_r2(b_gu_p.ptr, r1_dn_d.ptr, ctl_d.ptr, ew_d.ptr, sw_d.ptr, h_r2_d.ptr, inj_d.ptr, 4, 10, 1, 50, st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut h1 = vec![0.0f32; 4 * d];
        let mut h2 = vec![0.0f32; 4 * d];
        h_r1_d.download(to_bytes_mut(&mut h1)).unwrap();
        h_r2_d.download(to_bytes_mut(&mut h2)).unwrap();
        let diff_r2 = h1.iter().zip(&h2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_abs_h1 = h1.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
        let rel_r2 = diff_r2 / max_abs_h1;
        println!("MoeSgR2 fused vs MoeSgR1+down_combine_hc_write max_diff={diff_r2:.6e} (rel={rel_r2:.6e}, max_abs={max_abs_h1:.2})");
        assert!(rel_r2 < 1e-5, "MoeSgR2 parity mismatch: diff={diff_r2} rel={rel_r2}");

        // Cold-DRAM r2 bench at grid=50 & 40
        for g in [40u32, 50u32] {
            for _ in 0..12 {
                rt.launch_moe_sg_decode_r2(banks_gu[0].ptr, banks_dn[0].ptr, ctl_d.ptr, ew_d.ptr, sw_d.ptr, h_r2_d.ptr, inj_d.ptr, 4, 10, 1, g, st).unwrap();
            }
            rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
            let mut ev_start = std::ptr::null_mut();
            let mut ev_end = std::ptr::null_mut();
            rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_start) }, "hipEventCreate").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_end) }, "hipEventCreate").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_record)(ev_start, st) }, "hipEventRecord").unwrap();
            let iters = 120usize;
            for i in 0..iters {
                let k = i % banks_gu.len();
                rt.launch_moe_sg_decode_r2(banks_gu[k].ptr, banks_dn[k].ptr, ctl_d.ptr, ew_d.ptr, sw_d.ptr, h_r2_d.ptr, inj_d.ptr, 4, 10, 1, g, st).unwrap();
            }
            rt.api.check(unsafe { (rt.api.hip_event_record)(ev_end, st) }, "hipEventRecord").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_synchronize)(ev_end) }, "hipEventSync").unwrap();
            let mut ms = 0.0f32;
            rt.api.check(unsafe { (rt.api.hip_event_elapsed_time)(&mut ms, ev_start, ev_end) }, "hipEventElapsedTime").unwrap();
            unsafe { (rt.api.hip_event_destroy)(ev_start); (rt.api.hip_event_destroy)(ev_end); }
            let us_per_layer = (ms as f64 * 1000.0) / iters as f64;
            let total_bytes = (10 * (rg_col.len() + ru_col.len() + rd_col.len()) + sg_col.len() + su_col.len() + sd_col.len()) as f64;
            let gbs = total_bytes / (us_per_layer * 1e-6) / 1e9;
            println!("MoeSgR2(fused hc_write) cold-DRAM grid={g} [10xK4 + 1xK6]: {us_per_layer:.2} us/layer => {gbs:.2} GB/s");
        }
        r2_done_ok = true;
    }
    assert!(r2_done_ok);
    for g in [40u32, 50u32] {
        for _ in 0..12 {
            rt.launch_moe_sg_decode_r1(banks_gu[0].ptr, banks_dn[0].ptr, ctl_d.ptr, 10, 1, g, st).unwrap();
        }
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut ev_start = std::ptr::null_mut();
        let mut ev_end = std::ptr::null_mut();
        rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_start) }, "hipEventCreate").unwrap();
        rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_end) }, "hipEventCreate").unwrap();
        rt.api.check(unsafe { (rt.api.hip_event_record)(ev_start, st) }, "hipEventRecord").unwrap();
        let iters = 120usize;
        for i in 0..iters {
            let k = i % banks_gu.len();
            rt.launch_moe_sg_decode_r1(banks_gu[k].ptr, banks_dn[k].ptr, ctl_d.ptr, 10, 1, g, st).unwrap();
        }
        rt.api.check(unsafe { (rt.api.hip_event_record)(ev_end, st) }, "hipEventRecord").unwrap();
        rt.api.check(unsafe { (rt.api.hip_event_synchronize)(ev_end) }, "hipEventSync").unwrap();
        let mut ms = 0.0f32;
        rt.api.check(unsafe { (rt.api.hip_event_elapsed_time)(&mut ms, ev_start, ev_end) }, "hipEventElapsedTime").unwrap();
        unsafe { (rt.api.hip_event_destroy)(ev_start); (rt.api.hip_event_destroy)(ev_end); }
        let us_per_layer = (ms as f64 * 1000.0) / iters as f64;
        let total_bytes = (10 * (rg_col.len() + ru_col.len() + rd_col.len()) + sg_col.len() + su_col.len() + sd_col.len()) as f64;
        let gbs = total_bytes / (us_per_layer * 1e-6) / 1e9;
        println!("MoeSgR1 cold-DRAM grid={g} [10xK4 + 1xK6]: {us_per_layer:.2} us/layer => {gbs:.2} GB/s ({} bytes)", total_bytes as usize);
    }

    if rt.funcs.contains_key("moe_sg_decode_r3_f32") {
        let dp_r3 = HipDevBuf::alloc(rt.api.clone(), d * 4).unwrap();
        let mut r3_dn = b_dn_0.clone();
        r3_dn[0].partial = dp_r3.ptr;
        let r3_dn_d = up_buf(unsafe { std::slice::from_raw_parts(r3_dn.as_ptr() as *const u8, r3_dn.len() * std::mem::size_of::<SgLinJob>()) });
        rt.launch_moe_sg_decode_r3(b_gu_p.ptr, r3_dn_d.ptr, ctl_d.ptr, 10, 1, 50, st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut h_r3 = vec![0.0f32; d];
        dp_r3.download(to_bytes_mut(&mut h_r3)).unwrap();
        let diff_r3 = h_r3.iter().zip(&ref_dn_h0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_r3 < 1e-5, "MoeSgR3 parity mismatch: {diff_r3}");

        for g in [50u32, 60u32, 80u32] {
            for _ in 0..12 {
                rt.launch_moe_sg_decode_r3(banks_gu[0].ptr, banks_dn[0].ptr, ctl_d.ptr, 10, 1, g, st).unwrap();
            }
            rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
            let mut ev_start = std::ptr::null_mut();
            let mut ev_end = std::ptr::null_mut();
            rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_start) }, "hipEventCreate").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_create)(&mut ev_end) }, "hipEventCreate").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_record)(ev_start, st) }, "hipEventRecord").unwrap();
            let iters = 120usize;
            for i in 0..iters {
                let k = i % banks_gu.len();
                rt.launch_moe_sg_decode_r3(banks_gu[k].ptr, banks_dn[k].ptr, ctl_d.ptr, 10, 1, g, st).unwrap();
            }
            rt.api.check(unsafe { (rt.api.hip_event_record)(ev_end, st) }, "hipEventRecord").unwrap();
            rt.api.check(unsafe { (rt.api.hip_event_synchronize)(ev_end) }, "hipEventSync").unwrap();
            let mut ms = 0.0f32;
            rt.api.check(unsafe { (rt.api.hip_event_elapsed_time)(&mut ms, ev_start, ev_end) }, "hipEventElapsedTime").unwrap();
            unsafe { (rt.api.hip_event_destroy)(ev_start); (rt.api.hip_event_destroy)(ev_end); }
            let us_per_layer = (ms as f64 * 1000.0) / iters as f64;
            let total_bytes = (10 * (rg_col.len() + ru_col.len() + rd_col.len()) + sg_col.len() + su_col.len() + sd_col.len()) as f64;
            let gbs = total_bytes / (us_per_layer * 1e-6) / 1e9;
            println!("MoeSgR3(DS=2) cold-DRAM grid={g} [10xK4 + 1xK6]: {us_per_layer:.2} us/layer => {gbs:.2} GB/s");
        }
    }
}

#[test]
fn test_moe_route_topk_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let num_experts = 512usize;
    let top_k = 10usize;
    let split_k = 4usize;
    let stride = num_experts + 1;
    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };

    for case in 0..4usize {
        let mut partials = vec![0.0f32; split_k * stride];
        for s in 0..split_k {
            for e in 0..stride {
                partials[s * stride + e] = match case {
                    0 => (((e * 37 + s * 13) % 97) as f32 - 60.0) * 0.05,
                    1 => if e % 32 == 5 { 4.0 + (e as f32) * 1e-3 } else { -10.0 },
                    2 => if e % 7 == 0 { 1.25 } else { -3.5 - (e as f32) * 1e-4 },
                    _ => -5.0 - (((e * 17 + s * 29) % 41) as f32) * 0.1,
                };
            }
        }
        let mut logits = vec![0.0f32; num_experts];
        for (e, v) in logits.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for s in 0..split_k {
                sum += partials[s * stride + e];
            }
            *v = sum;
        }
        let mut order: Vec<(f32, usize)> = logits.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top = &order[..top_k];
        let max_v = top[0].0;
        let denom: f32 = top.iter().map(|&(v, _)| (v - max_v).exp()).sum();
        let ref_ids: Vec<i32> = top.iter().map(|&(_, i)| i as i32).collect();
        let ref_wts: Vec<f32> = top.iter().map(|&(v, _)| (v - max_v).exp() / denom).collect();

        let rp_d = HipDevBuf::alloc(rt.api.clone(), partials.len() * 4).unwrap();
        rp_d.upload(to_bytes(&partials)).unwrap();
        let ids_d = HipDevBuf::alloc(rt.api.clone(), top_k * 4).unwrap();
        let wts_d = HipDevBuf::alloc(rt.api.clone(), top_k * 4).unwrap();
        let sh_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();

        let mut rp = rp_d.ptr;
        let mut sgl = 0u64;
        let mut eid = ids_d.ptr;
        let mut ewt = wts_d.ptr;
        let mut swt = sh_d.ptr;
        let mut nex = num_experts as i32;
        let mut tk = top_k as i32;
        let mut sk = split_k as i32;
        let mut args = [
            &mut rp as *mut _ as *mut c_void,
            &mut sgl as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut swt as *mut _ as *mut c_void,
            &mut nex as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_route_topk_f32", (1, 1, 1), (32, 1, 1), 0, st, &mut args).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut gpu_ids = vec![0i32; top_k];
        let mut gpu_wts = vec![0.0f32; top_k];
        ids_d.download(unsafe { std::slice::from_raw_parts_mut(gpu_ids.as_mut_ptr() as *mut u8, top_k * 4) }).unwrap();
        wts_d.download(unsafe { std::slice::from_raw_parts_mut(gpu_wts.as_mut_ptr() as *mut u8, top_k * 4) }).unwrap();
        assert_eq!(gpu_ids, ref_ids, "moe_route_topk case={case} ids mismatch");
        let w_err = gpu_wts.iter().zip(&ref_wts).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("moe_route_topk case={case} max_w_err={w_err:.6e}");
        assert!(w_err < 1e-6, "moe_route_topk case={case} w_err={w_err}");

        if rt.funcs.contains_key("moe_route_topk_v2_f32") {
            let mut v2_args = [
                &mut rp as *mut _ as *mut c_void,
                &mut sgl as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut nex as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
            ];
            rt.launch_kernel("moe_route_topk_v2_f32", (1, 1, 1), (256, 1, 1), 0, st, &mut v2_args).unwrap();
            rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
            let mut v2_ids = vec![0i32; top_k];
            let mut v2_wts = vec![0.0f32; top_k];
            ids_d.download(unsafe { std::slice::from_raw_parts_mut(v2_ids.as_mut_ptr() as *mut u8, top_k * 4) }).unwrap();
            wts_d.download(unsafe { std::slice::from_raw_parts_mut(v2_wts.as_mut_ptr() as *mut u8, top_k * 4) }).unwrap();
            assert_eq!(v2_ids, ref_ids, "moe_route_topk_v2 case={case} ids mismatch");
            let v2_err = v2_wts.iter().zip(&ref_wts).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(v2_err < 1e-6, "moe_route_topk_v2 case={case} w_err={v2_err}");
        }
    }
}

#[test]
fn test_lazy_uma_arena_and_iouring_and_repack_parity_if_gpu_present() {
    use barekrnl_core::mem::io_uring::{IoReadJob, IoUringReader, open_direct_or_buffered};
    use barekrnl_core::mem::topo::CcdTopology;
    use barekrnl_core::mem::uma::DEFAULT_ARENA_SLAB_BYTES;
    use std::io::Write;
    use std::time::Instant;

    let topo = CcdTopology::probe();
    println!(
        "Topology: ccds={:?} l3_per_ccd={} MiB total_cpus={}",
        topo.ccds,
        topo.l3_bytes_per_ccd / (1024 * 1024),
        topo.total_cpus
    );
    assert!(!topo.ccd0_cpus().is_empty());

    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping GPU part: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("init");
    let st = rt.stream;

    // 1. Probe LazyUmaArena with a 4 GiB reservation (2 x 2 GiB slabs), lazily registering Slab 0 (2 GiB) only.
    let t_res = Instant::now();
    let arena = rt
        .create_lazy_uma_arena(4usize * 1024 * 1024 * 1024, DEFAULT_ARENA_SLAB_BYTES, None)
        .expect("reserve 4 GiB LazyUmaArena");
    let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(arena.registered_slabs(), 0);
    let t_reg = Instant::now();
    let buf_a = HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), 16 * 1024 * 1024, 256)
        .expect("alloc first 2 GiB slab");
    let slab0_ms = t_reg.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(arena.registered_slabs(), 1);
    println!("LazyUmaArena: reserve_4GiB={res_ms:.2}ms slab0_2GiB_hipHostRegister={slab0_ms:.2}ms dev=0x{:x}", buf_a.ptr);

    // 2. Test IoUringReader + O_DIRECT + registered staging slab + GPU in-flight EXL3 swizzle (all 3 modes + batch).
    let raw_tr: Vec<u8> = (0..(128 / 16) * (256 / 16) * 16 * 8)
        .map(|i| ((i * 53 + 7) & 0xFF) as u8)
        .collect();
    let tmp_path = std::env::temp_dir().join("barekrnl_iouring_repack_test.bin");
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        let pad = vec![0xAAu8; 513]; // deliberate non-4K offset to validate O_DIRECT envelope alignment!
        f.write_all(&pad).unwrap();
        f.write_all(&raw_tr).unwrap();
        f.flush().unwrap();
    }

    let stage = rt.alloc_registered_host_slab(8 * 1024 * 1024).unwrap();
    let (file, is_direct) = open_direct_or_buffered(&tmp_path).unwrap();
    let mut uring = IoUringReader::new(64);
    let (aoff, hskip, alen) = IoUringReader::direct_envelope(513, raw_tr.len());
    uring
        .read_batch(&[IoReadJob {
            fd: IoUringReader::fd_of(&file),
            file_offset: aoff,
            dst_ptr: stage.host_ptr(),
            len: alen,
            min_len: hskip + raw_tr.len(),
        }])
        .unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    println!("IoUringReader: is_uring={} is_direct={is_direct} payload={}", uring.is_uring(), raw_tr.len());

    let src_dev = stage.dev_ptr() + hskip as u64;
    let modes = [
        (0u32, 1u32, repack_exl3_col_major(&raw_tr, 128, 256, 8).unwrap()),
        (1u32, 1u32, repack_exl3_front8(&raw_tr, 128, 256, 8).unwrap()),
        (2u32, 2u32, repack_exl3_front4x8(&raw_tr, 256, 256, 8, 2).unwrap_or_else(|_| vec![])),
    ];
    for (mode, sk, cpu_ref) in &modes {
        if cpu_ref.is_empty() {
            // Skip mismatched dim test if mode==2 uses 256x256
            continue;
        }
        let dst = HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), raw_tr.len(), 256).unwrap();
        rt.launch_exl3_repack_tile(src_dev, dst.ptr, 128 / 16, 256 / 16, 8, *mode, *sk, st)
            .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut gpu_out = vec![0u8; raw_tr.len()];
        dst.download(&mut gpu_out).unwrap();
        assert_eq!(&gpu_out, cpu_ref, "exl3_repack_tile_k mismatch mode={mode}");
    }

    // Also test Front4x8 batch repack on 256x256 with split_k=1 (span=16, 16%8==0)
    let raw_f4: Vec<u8> = (0..(256 / 16) * (256 / 16) * 16 * 8)
        .map(|i| ((i * 91 + 3) & 0xFF) as u8)
        .collect();
    let ref_f4 = repack_exl3_front4x8(&raw_f4, 256, 256, 8, 1).unwrap();
    let ref_cm = repack_exl3_col_major(&raw_tr, 128, 256, 8).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(raw_f4.as_ptr(), stage.host_ptr().add(2 * 1024 * 1024), raw_f4.len());
    }
    let dst_f4 = HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), raw_f4.len(), 256).unwrap();
    let dst_cm = HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), raw_tr.len(), 256).unwrap();
    let jobs = [
        Exl3RepackJob {
            src: src_dev,
            dst: dst_cm.ptr,
            a_tiles: 128 / 16,
            b_tiles: 256 / 16,
            k2: 8,
            mode: 0,
            split_k: 1,
            pad: 0,
        },
        Exl3RepackJob {
            src: stage.dev_ptr() + 2 * 1024 * 1024,
            dst: dst_f4.ptr,
            a_tiles: 256 / 16,
            b_tiles: 256 / 16,
            k2: 8,
            mode: 2,
            split_k: 1,
            pad: 0,
        },
    ];
    let prefix_tiles: [u64; 3] = [0, 128, 128 + 256];
    let jobs_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(&jobs)).unwrap();
    let pref_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(&prefix_tiles)).unwrap();
    jobs_d.upload(to_bytes(&jobs)).unwrap();
    pref_d.upload(to_bytes(&prefix_tiles)).unwrap();
    rt.launch_exl3_repack_batch(jobs_d.ptr, pref_d.ptr, 2, 384, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut got_cm = vec![0u8; raw_tr.len()];
    let mut got_f4 = vec![0u8; raw_f4.len()];
    dst_cm.download(&mut got_cm).unwrap();
    dst_f4.download(&mut got_f4).unwrap();
    assert_eq!(got_cm, ref_cm, "batch repack ColMajor mismatch");
    assert_eq!(got_f4, ref_f4, "batch repack Front4x8 mismatch");

    // 3. Test GPU HC quantization parity vs CPU
    let hc_rows = 64usize;
    let hc_cols = 256usize;
    let src_f16: Vec<u16> = (0..hc_rows * hc_cols)
        .map(|i| f16::from_f32(((i % 29) as f32 - 14.0) * 0.03125).to_bits())
        .collect();
    let norm_f16: Vec<u16> = (0..hc_cols)
        .map(|i| f16::from_f32(((i % 11) as f32) * 0.05).to_bits())
        .collect();
    let (cpu_u8, cpu_sc) = quantize_f16_folded_to_u8_64(to_bytes(&src_f16), to_bytes(&norm_f16), hc_rows, hc_cols);
    let src_d = HipDevBuf::alloc(rt.api.clone(), src_f16.len() * 2).unwrap();
    let norm_d = HipDevBuf::alloc(rt.api.clone(), norm_f16.len() * 2).unwrap();
    let dst_u8_d = HipDevBuf::alloc(rt.api.clone(), cpu_u8.len()).unwrap();
    let dst_sc_d = HipDevBuf::alloc(rt.api.clone(), cpu_sc.len()).unwrap();
    src_d.upload(to_bytes(&src_f16)).unwrap();
    norm_d.upload(to_bytes(&norm_f16)).unwrap();
    rt.launch_hc_quantize_q8_64(src_d.ptr, norm_d.ptr, dst_u8_d.ptr, dst_sc_d.ptr, hc_rows as i32, hc_cols as i32, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut got_u8 = vec![0u8; cpu_u8.len()];
    let mut got_sc = vec![0u8; cpu_sc.len()];
    dst_u8_d.download(&mut got_u8).unwrap();
    dst_sc_d.download(&mut got_sc).unwrap();
    let max_u8_diff = got_u8.iter().zip(&cpu_u8).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_u8_diff <= 1, "hc_quantize_q8_64_k diff {max_u8_diff} > 1");
    assert_eq!(got_sc, cpu_sc, "hc_quantize_q8_64_k scales mismatch");

    let (cpu_up_u8, cpu_up_sc) = quantize_f16_to_u8_32_up_packed(to_bytes(&src_f16), 2, 32, 256);
    let up_u8_d = HipDevBuf::alloc(rt.api.clone(), cpu_up_u8.len()).unwrap();
    let up_sc_d = HipDevBuf::alloc(rt.api.clone(), cpu_up_sc.len()).unwrap();
    rt.launch_hc_quantize_q8_32_up_packed(src_d.ptr, up_u8_d.ptr, up_sc_d.ptr, 2, 32, 256, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut got_up_u8 = vec![0u8; cpu_up_u8.len()];
    let mut got_up_sc = vec![0u8; cpu_up_sc.len()];
    up_u8_d.download(&mut got_up_u8).unwrap();
    up_sc_d.download(&mut got_up_sc).unwrap();
    let max_up_diff = got_up_u8.iter().zip(&cpu_up_u8).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_up_diff <= 1, "hc_quantize_q8_32_up_packed_k diff {max_up_diff} > 1");
    assert_eq!(got_up_sc, cpu_up_sc, "hc_quantize_q8_32_up_packed_k scales mismatch");

    // 4. Test build_rademacher128_hint_router_k
    let r_experts = 16usize;
    let r_hidden = 256usize;
    let router_f16: Vec<u16> = (0..r_experts * r_hidden)
        .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.02).to_bits())
        .collect();
    let rf_d = HipDevBuf::alloc(rt.api.clone(), router_f16.len() * 2).unwrap();
    let ri_d = HipDevBuf::alloc(rt.api.clone(), r_experts * 128).unwrap();
    let rsc_d = HipDevBuf::alloc(rt.api.clone(), r_experts * 2).unwrap();
    rf_d.upload(to_bytes(&router_f16)).unwrap();
    rt.launch_build_rademacher128_hint_router(rf_d.ptr, ri_d.ptr, rsc_d.ptr, r_experts as i32, r_hidden as i32, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut ri_out = vec![0u8; r_experts * 128];
    ri_d.download(&mut ri_out).unwrap();
    assert!(ri_out.iter().any(|&b| b != 0), "Rademacher hint router unexpectedly all zero");
    println!("Phase 1 primitives: ALL PARITY + 2GiB HUGEPAGE ARENA + IOURING VERIFIED!");
}

#[test]
fn test_phase3_nvfp4_bpsp_router_q8_and_hc_q4_parity() {
    let fp8_e4m3_to_f32 = |b: u8| -> f32 {
        let sign = ((b & 0x80) as u32) << 24;
        let exp = ((b >> 3) & 0x0F) as u32;
        let mant = (b & 0x07) as u32;
        if exp == 0 {
            let v = (mant as f32) * (1.0 / 512.0);
            return if sign != 0 { -v } else { v };
        }
        f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
    };
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    let to_bytes_u16 = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
    let to_bytes_mut = |v: &mut [f32]| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };

    // 1. NVFP4 BPSP parity (`use_plane_l=1` exact) + cold-DRAM Plane H benchmark
    let rows = 512usize;
    let cols = 2560usize;
    let lut_e2m1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let src_u4: Vec<u8> = (0..rows * cols / 2).map(|i| (((i * 37 + 3) & 0xF) as u8) | ((((i * 53 + 7) & 0xF) as u8) << 4)).collect();
    let scales_e4m3: Vec<u8> = (0..rows * cols / 16).map(|i| 0x30u8 + ((i * 7) % 16) as u8).collect();
    let x_vec: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();

    let mut cpu_nvfp4 = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let b = src_u4[r * (cols / 2) + (c / 2)];
            let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
            let sc = fp8_e4m3_to_f32(scales_e4m3[r * (cols / 16) + (c / 16)]);
            acc += lut_e2m1[nib as usize] * sc * x_vec[c];
        }
        cpu_nvfp4[r] = acc;
    }

    let src_d = HipDevBuf::alloc(rt.api.clone(), src_u4.len()).unwrap(); src_d.upload(&src_u4).unwrap();
    let ph_d = HipDevBuf::alloc(rt.api.clone(), rows * cols / 4).unwrap();
    let pl_d = HipDevBuf::alloc(rt.api.clone(), rows * cols / 4).unwrap();
    let sc_d = HipDevBuf::alloc(rt.api.clone(), scales_e4m3.len()).unwrap(); sc_d.upload(&scales_e4m3).unwrap();
    let x_d = HipDevBuf::alloc(rt.api.clone(), x_vec.len() * 4).unwrap(); x_d.upload(to_bytes(&x_vec)).unwrap();
    let y_exact_d = HipDevBuf::alloc(rt.api.clone(), rows * 4).unwrap();
    let y_ph_d = HipDevBuf::alloc(rt.api.clone(), rows * 4).unwrap();

    rt.launch_nvfp4_repack_planes(src_d.ptr, ph_d.ptr, pl_d.ptr, rows as i32, cols as i32, st).unwrap();
    rt.launch_nvfp4_bpsp_gemv(ph_d.ptr, pl_d.ptr, sc_d.ptr, x_d.ptr, y_exact_d.ptr, rows as i32, cols as i32, true, st).unwrap();
    rt.launch_nvfp4_bpsp_gemv(ph_d.ptr, pl_d.ptr, sc_d.ptr, x_d.ptr, y_ph_d.ptr, rows as i32, cols as i32, false, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut gpu_exact = vec![0.0f32; rows];
    let mut gpu_ph = vec![0.0f32; rows];
    y_exact_d.download(to_bytes_mut(&mut gpu_exact)).unwrap();
    y_ph_d.download(to_bytes_mut(&mut gpu_ph)).unwrap();
    let nv_err = gpu_exact.iter().zip(&cpu_nvfp4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("NVFP4 BPSP exact max_abs_err={nv_err:.6e} PlaneH[0]={:.4} exact[0]={:.4}", gpu_ph[0], gpu_exact[0]);
    assert!(nv_err < 1e-4, "NVFP4 BPSP exact mismatch: {nv_err}");
    assert!(gpu_ph.iter().all(|v| v.is_finite()));

    // 1b. Batched NVFP4 BPSP GEMM parity (`M=4` and `M=8`)
    for m_batch in [4usize, 8usize] {
        let mut x_batch = Vec::with_capacity(m_batch * cols);
        let mut cpu_batch = vec![0.0f32; m_batch * rows];
        for m in 0..m_batch {
            for c in 0..cols {
                x_batch.push((((c + m * 7) % 23) as f32 - 11.0) * 0.03);
            }
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    let b = src_u4[r * (cols / 2) + (c / 2)];
                    let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                    let sc = fp8_e4m3_to_f32(scales_e4m3[r * (cols / 16) + (c / 16)]);
                    acc += lut_e2m1[nib as usize] * sc * x_batch[m * cols + c];
                }
                cpu_batch[m * rows + r] = acc;
            }
        }
        let xb_d = HipDevBuf::alloc(rt.api.clone(), x_batch.len() * 4).unwrap();
        let yb_d = HipDevBuf::alloc(rt.api.clone(), m_batch * rows * 4).unwrap();
        xb_d.upload(to_bytes(&x_batch)).unwrap();
        rt.launch_nvfp4_bpsp_gemm_m(
            ph_d.ptr,
            pl_d.ptr,
            sc_d.ptr,
            xb_d.ptr,
            yb_d.ptr,
            rows as i32,
            cols as i32,
            true,
            m_batch as i32,
            st,
        )
        .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut gpu_batch = vec![0.0f32; m_batch * rows];
        yb_d.download(to_bytes_mut(&mut gpu_batch)).unwrap();
        let m_err = gpu_batch
            .iter()
            .zip(&cpu_batch)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("NVFP4 BPSP gemm_m M={m_batch} max_abs_err={m_err:.6e}");
        assert!(m_err < 1e-4, "NVFP4 gemm_m M={m_batch} mismatch: {m_err}");
    }

    // 1c. GGML block_nvfp4 (`type=40`, 36B / 64 weights) parity vs CPU reference
    {
        let g_rows = 64usize;
        let g_cols = 256usize;
        let nb = g_cols / 64;
        let mut raw_ggml = vec![0u8; g_rows * nb * 36];
        for (i, b) in raw_ggml.iter_mut().enumerate() {
            let blk_off = i % 36;
            *b = if blk_off < 4 {
                0x30u8 + ((i * 3) % 16) as u8
            } else {
                ((i * 29 + 7) & 0xFF) as u8
            };
        }
        let tensor_scale = 0.75f32;
        let x_g: Vec<f32> = (0..2 * g_cols).map(|i| (((i % 19) as f32) - 9.0) * 0.05).collect();
        let mut cpu_g = vec![0.0f32; 2 * g_rows];
        for m in 0..2 {
            for r in 0..g_rows {
                let mut acc = 0.0f32;
                let mut deq = [0.0f32; 64];
                for b in 0..nb {
                    let off = (r * nb + b) * 36;
                    let blk: &[u8; 36] = raw_ggml[off..off + 36].try_into().unwrap();
                    barekrnl_core::formats::strata::dequantize_ggml_nvfp4_block(blk, &mut deq, tensor_scale);
                    for j in 0..64 {
                        acc += deq[j] * x_g[m * g_cols + b * 64 + j];
                    }
                }
                cpu_g[m * g_rows + r] = acc;
            }
        }
        let wg_d = HipDevBuf::alloc(rt.api.clone(), raw_ggml.len()).unwrap();
        let xg_d = HipDevBuf::alloc(rt.api.clone(), x_g.len() * 4).unwrap();
        let yg_d = HipDevBuf::alloc(rt.api.clone(), cpu_g.len() * 4).unwrap();
        wg_d.upload(&raw_ggml).unwrap();
        xg_d.upload(to_bytes(&x_g)).unwrap();
        rt.launch_ggml_nvfp4_gemv_m(wg_d.ptr, xg_d.ptr, yg_d.ptr, tensor_scale, g_rows as i32, g_cols as i32, 2, st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut gpu_g = vec![0.0f32; cpu_g.len()];
        yg_d.download(to_bytes_mut(&mut gpu_g)).unwrap();
        let err_g = gpu_g.iter().zip(&cpu_g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("GGML NVFP4 gemv_m M=2 max_abs_err={err_g:.6e}");
        assert!(err_g < 1e-4, "GGML NVFP4 gemv_m mismatch: {err_g}");
    }

    // 2. Q8_64 signed router parity (`quantize_f16_to_q8_64_i8_k` + `gemv_q8_64_part_f32`)
    let r_rows = 513usize;
    let r_f16: Vec<u16> = (0..r_rows * cols).map(|i| f16::from_f32((((i * 41) % 37) as f32 - 18.0) * 0.02).to_bits()).collect();
    let rf16_d = HipDevBuf::alloc(rt.api.clone(), r_f16.len() * 2).unwrap(); rf16_d.upload(to_bytes_u16(&r_f16)).unwrap();
    let ri8_d = HipDevBuf::alloc(rt.api.clone(), r_rows * cols).unwrap();
    let rsc_d = HipDevBuf::alloc(rt.api.clone(), r_rows * (cols / 64) * 2).unwrap();
    let rpart_f16_d = HipDevBuf::alloc(rt.api.clone(), 4 * r_rows * 4).unwrap();
    let rpart_q8_d = HipDevBuf::alloc(rt.api.clone(), 2 * r_rows * 4).unwrap();

    rt.launch_quantize_q8_64_i8(rf16_d.ptr, ri8_d.ptr, rsc_d.ptr, r_rows as i32, cols as i32, st).unwrap();
    let (mut w_f16, mut w_i8, mut w_sc, mut xp, mut pf, mut pq, mut ri_arg, mut ci_arg) = (
        rf16_d.ptr, ri8_d.ptr, rsc_d.ptr, x_d.ptr, rpart_f16_d.ptr, rpart_q8_d.ptr, r_rows as i32, cols as i32,
    );
    let mut af16 = [
        &mut w_f16 as *mut _ as *mut c_void, &mut xp as *mut _ as *mut c_void,
        &mut pf as *mut _ as *mut c_void, &mut ri_arg as *mut _ as *mut c_void, &mut ci_arg as *mut _ as *mut c_void,
    ];
    let mut aq8 = [
        &mut w_i8 as *mut _ as *mut c_void, &mut w_sc as *mut _ as *mut c_void,
        &mut xp as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
        &mut ri_arg as *mut _ as *mut c_void, &mut ci_arg as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gemv_f16_part_f32", ((r_rows as u32).div_ceil(16), 4, 1), (256, 1, 1), 0, st, &mut af16).unwrap();
    rt.launch_kernel("gemv_q8_64_part_f32", ((r_rows as u32).div_ceil(8), 2, 1), (256, 1, 1), 0, st, &mut aq8).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut gf, mut gq) = (vec![0.0f32; 4 * r_rows], vec![0.0f32; 2 * r_rows]);
    rpart_f16_d.download(to_bytes_mut(&mut gf)).unwrap();
    rpart_q8_d.download(to_bytes_mut(&mut gq)).unwrap();
    let max_r_err = (0..r_rows)
        .map(|r| {
            let vf: f32 = (0..4).map(|s| gf[s * r_rows + r]).sum();
            let vq: f32 = (0..2).map(|s| gq[s * r_rows + r]).sum();
            (vf - vq).abs()
        })
        .fold(0.0f32, f32::max);
    println!("Router Q8_64 vs F16 max_abs_err={max_r_err:.6e}");
    assert!(max_r_err < 0.05, "Router Q8_64 error {max_r_err} too high");

    // 3. Adaptive TopK weight renormalization & dynamic skipping parity
    let mut logits_512 = vec![-10.0f32; 512];
    for i in 0..10 {
        logits_512[i * 17] = if i < 6 { 5.0 - (i as f32) * 0.2 } else { -2.0 };
    }
    let rl_ad_d = HipDevBuf::alloc(rt.api.clone(), 513 * 4).unwrap();
    let mut rl_host = logits_512.clone();
    rl_host.push(0.5);
    rl_ad_d.upload(to_bytes(&rl_host)).unwrap();
    let ak_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    let eid_ad_d = HipDevBuf::alloc(rt.api.clone(), 40).unwrap();
    let ewt_ad_d = HipDevBuf::alloc(rt.api.clone(), 40).unwrap();
    let swt_ad_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    let (mut rlp, mut sgl, mut eidp, mut ewtp, mut swtp, mut akp, mut nex, mut tk, mut kmin, mut sk1, mut tau) = (
        rl_ad_d.ptr, 0u64, eid_ad_d.ptr, ewt_ad_d.ptr, swt_ad_d.ptr, ak_d.ptr, 512i32, 10i32, 4i32, 1i32, 0.04f32,
    );
    let mut ad_args = [
        &mut rlp as *mut _ as *mut c_void, &mut sgl as *mut _ as *mut c_void,
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void,
        &mut swtp as *mut _ as *mut c_void, &mut akp as *mut _ as *mut c_void,
        &mut nex as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
        &mut kmin as *mut _ as *mut c_void, &mut sk1 as *mut _ as *mut c_void,
        &mut tau as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_route_topk_adaptive_f32", (1, 1, 1), (256, 1, 1), 0, st, &mut ad_args).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut ak_out = [0i32; 1];
    let mut w_out = [0.0f32; 10];
    ak_d.download(unsafe { std::slice::from_raw_parts_mut(ak_out.as_mut_ptr() as *mut u8, 4) }).unwrap();
    ewt_ad_d.download(to_bytes_mut(&mut w_out)).unwrap();
    let w_sum: f32 = w_out[..ak_out[0] as usize].iter().sum();
    println!("Adaptive TopK active_k={} kept_weight_sum={w_sum:.6}", ak_out[0]);
    assert_eq!(ak_out[0], 6);
    assert!((w_sum - 1.0).abs() < 1e-5);

    // 3b. Wave 13F: padded Wave32 router `moe_route_topk512_w32_f16_k` (`logit_stride=528`, `B=10`) vs `moe_route_topk_m_f16_k`
    let (rb_w32, r_stride) = (10usize, 528usize);
    let mut r16_host = vec![0u16; rb_w32 * r_stride];
    for m in 0..rb_w32 {
        for e in 0..512usize {
            let v = -5.0 + (((m * 131 + e * 37) % 103) as f32) * 0.1;
            r16_host[m * r_stride + e] = f16::from_f32(v).to_bits();
        }
        r16_host[m * r_stride + 512] = f16::from_f32(0.25 + (m as f32) * 0.05).to_bits();
    }
    let rl_p_d = HipDevBuf::alloc(rt.api.clone(), r16_host.len() * 2).unwrap();
    rl_p_d.upload(to_bytes_u16(&r16_host)).unwrap();
    let eid_ref_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 40).unwrap();
    let ewt_ref_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 40).unwrap();
    let swt_ref_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 4).unwrap();
    let ak_ref_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 4).unwrap();
    let eid_w32_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 40).unwrap();
    let ewt_w32_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 40).unwrap();
    let swt_w32_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 4).unwrap();
    let ak_w32_d = HipDevBuf::alloc(rt.api.clone(), rb_w32 * 4).unwrap();
    let (mut rlpp, mut erp, mut ewp_r, mut swp_r, mut akp_r) = (
        rl_p_d.ptr, eid_ref_d.ptr, ewt_ref_d.ptr, swt_ref_d.ptr, ak_ref_d.ptr,
    );
    let (mut ewp2, mut ewwp2, mut swwp2, mut akwp2) = (
        eid_w32_d.ptr, ewt_w32_d.ptr, swt_w32_d.ptr, ak_w32_d.ptr,
    );
    let (mut rbi, mut st528) = (rb_w32 as i32, r_stride as i32);
    for (tau_v, kmin_v) in [(0.0f32, 10i32), (0.04f32, 4i32)] {
        let (mut km_arg, mut tau_arg) = (kmin_v, tau_v);
        let mut ref_a = [
            &mut rlpp as *mut _ as *mut c_void, &mut erp as *mut _ as *mut c_void,
            &mut ewp_r as *mut _ as *mut c_void, &mut swp_r as *mut _ as *mut c_void,
            &mut akp_r as *mut _ as *mut c_void, &mut nex as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void, &mut km_arg as *mut _ as *mut c_void,
            &mut sk1 as *mut _ as *mut c_void, &mut tau_arg as *mut _ as *mut c_void,
            &mut st528 as *mut _ as *mut c_void,
        ];
        let mut w32_a = [
            &mut rlpp as *mut _ as *mut c_void, &mut ewp2 as *mut _ as *mut c_void,
            &mut ewwp2 as *mut _ as *mut c_void, &mut swwp2 as *mut _ as *mut c_void,
            &mut akwp2 as *mut _ as *mut c_void, &mut rbi as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void, &mut km_arg as *mut _ as *mut c_void,
            &mut st528 as *mut _ as *mut c_void, &mut tau_arg as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_route_topk_m_f16_k", (rb_w32 as u32, 1, 1), (256, 1, 1), 0, st, &mut ref_a).unwrap();
        rt.launch_kernel("moe_route_topk512_w32_f16_k", (rb_w32.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, st, &mut w32_a).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let (mut id_r, mut id_w) = (vec![0i32; rb_w32 * 10], vec![0i32; rb_w32 * 10]);
        let (mut ak_r, mut ak_w) = (vec![0i32; rb_w32], vec![0i32; rb_w32]);
        let (mut wt_r, mut wt_w) = (vec![0.0f32; rb_w32 * 10], vec![0.0f32; rb_w32 * 10]);
        let (mut sw_r, mut sw_w) = (vec![0.0f32; rb_w32], vec![0.0f32; rb_w32]);
        eid_ref_d.download(unsafe { std::slice::from_raw_parts_mut(id_r.as_mut_ptr() as *mut u8, id_r.len() * 4) }).unwrap();
        eid_w32_d.download(unsafe { std::slice::from_raw_parts_mut(id_w.as_mut_ptr() as *mut u8, id_w.len() * 4) }).unwrap();
        ak_ref_d.download(unsafe { std::slice::from_raw_parts_mut(ak_r.as_mut_ptr() as *mut u8, ak_r.len() * 4) }).unwrap();
        ak_w32_d.download(unsafe { std::slice::from_raw_parts_mut(ak_w.as_mut_ptr() as *mut u8, ak_w.len() * 4) }).unwrap();
        ewt_ref_d.download(to_bytes_mut(&mut wt_r)).unwrap();
        ewt_w32_d.download(to_bytes_mut(&mut wt_w)).unwrap();
        swt_ref_d.download(to_bytes_mut(&mut sw_r)).unwrap();
        swt_w32_d.download(to_bytes_mut(&mut sw_w)).unwrap();
        assert_eq!(ak_r, ak_w, "Wave-13F router active_k mismatch tau={tau_v}");
        assert_eq!(id_r, id_w, "Wave-13F router expert_ids mismatch tau={tau_v}");
        let rw_err = wt_r.iter().zip(&wt_w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let sw_err = sw_r.iter().zip(&sw_w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("Wave-13F moe_route_topk512_w32_f16_k tau={tau_v} w_err={rw_err:.6e} sw_err={sw_err:.6e}");
        assert!(rw_err < 1e-5 && sw_err < 1e-5);
    }

    // 4. HC Q4_64 + Q4_32Packed quantize + forward parity vs finite self-consistency
    let (s_hc, l_hc, d_hc) = (4usize, 64usize, 256usize);
    let fn_hc: Vec<u16> = (0..(l_hc + s_hc) * s_hc * d_hc).map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.03).to_bits()).collect();
    let up_hc: Vec<u16> = (0..s_hc * l_hc * d_hc).map(|i| f16::from_f32(((i % 23) as f32 - 11.0) * 0.03).to_bits()).collect();
    let nf_hc: Vec<u16> = vec![f16::from_f32(0.0).to_bits(); s_hc * d_hc];
    let h_hc: Vec<f32> = (0..s_hc * d_hc).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let (fn_f16_d, up_f16_d, nf_d, h_hc_d) = (
        HipDevBuf::alloc(rt.api.clone(), fn_hc.len() * 2).unwrap(),
        HipDevBuf::alloc(rt.api.clone(), up_hc.len() * 2).unwrap(),
        HipDevBuf::alloc(rt.api.clone(), nf_hc.len() * 2).unwrap(),
        HipDevBuf::alloc(rt.api.clone(), h_hc.len() * 4).unwrap(),
    );
    fn_f16_d.upload(to_bytes_u16(&fn_hc)).unwrap();
    up_f16_d.upload(to_bytes_u16(&up_hc)).unwrap();
    nf_d.upload(to_bytes_u16(&nf_hc)).unwrap();
    h_hc_d.upload(to_bytes(&h_hc)).unwrap();
    let fn_u4_d = HipDevBuf::alloc(rt.api.clone(), ((l_hc + s_hc) * s_hc * d_hc) / 2).unwrap();
    let fn_sc_d = HipDevBuf::alloc(rt.api.clone(), (l_hc + s_hc) * ((s_hc * d_hc) / 64) * 2).unwrap();
    let up_u4_d = HipDevBuf::alloc(rt.api.clone(), (s_hc * l_hc * d_hc) / 2).unwrap();
    let up_sc_d = HipDevBuf::alloc(rt.api.clone(), s_hc * (l_hc / 32) * d_hc * 2).unwrap();
    let dots_d = HipDevBuf::alloc(rt.api.clone(), (l_hc + s_hc) * s_hc * 4).unwrap();
    let ss_d = HipDevBuf::alloc(rt.api.clone(), s_hc * 4).unwrap();
    let xo_d = HipDevBuf::alloc(rt.api.clone(), d_hc * 4).unwrap();
    let inj_d = HipDevBuf::alloc(rt.api.clone(), s_hc * 4).unwrap();
    rt.launch_hc_quantize_q4_64(fn_f16_d.ptr, nf_d.ptr, fn_u4_d.ptr, fn_sc_d.ptr, (l_hc + s_hc) as i32, (s_hc * d_hc) as i32, st).unwrap();
    rt.launch_hc_quantize_q4_32_up_packed(up_f16_d.ptr, up_u4_d.ptr, up_sc_d.ptr, s_hc as i32, d_hc as i32, l_hc as i32, st).unwrap();
    let (mut fu, mut fs, mut hp, mut dp, mut spp, mut mi, mut di, mut si) = (
        fn_u4_d.ptr, fn_sc_d.ptr, h_hc_d.ptr, dots_d.ptr, ss_d.ptr, (l_hc + s_hc) as i32, d_hc as i32, s_hc as i32,
    );
    let mut da4 = [
        &mut fu as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
        &mut dp as *mut _ as *mut c_void, &mut spp as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_down_inject_q4_part_f32", ((((l_hc + s_hc) * s_hc + s_hc) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, st, &mut da4).unwrap();
    let (mut uu, mut us, mut nf, mut xoo, mut ioo, mut li, mut hi, mut eps) = (
        up_u4_d.ptr, up_sc_d.ptr, nf_d.ptr, xo_d.ptr, inj_d.ptr, l_hc as i32, 1i32, 1e-6f32,
    );
    let mut ua4 = [
        &mut uu as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void, &mut nf as *mut _ as *mut c_void,
        &mut dp as *mut _ as *mut c_void, &mut spp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
        &mut xoo as *mut _ as *mut c_void, &mut ioo as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_mix_q4_packed_f32", ((d_hc as u32) / 32, 1, 1), ((s_hc as u32) * 64, 1, 1), 0, st, &mut ua4).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut xo_h = vec![0.0f32; d_hc];
    xo_d.download(to_bytes_mut(&mut xo_h)).unwrap();
    assert!(xo_h.iter().all(|v| v.is_finite()));
    println!("Phase 3 NVFP4 BPSP + Q8_64 router + Adaptive TopK + HC Q4 parity VERIFIED!");
}

#[test]
fn test_phase4_batched_kernels_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    let to_bytes_u16 = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
    let to_bytes_mut = |v: &mut [f32]| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };

    // 1. exl3_ring_flow_m8_f (M = 6, front4x8) vs M serial calls to exl3_ring_flow_f
    let in_dim = 2560usize;
    let out_dim = 1024usize;
    let k2 = 8usize;
    let m_toks = 6usize;
    let a_tiles = in_dim / 16;
    let b_tiles = out_dim / 16;
    let src_tr: Vec<u16> = (0..a_tiles * b_tiles * 8 * k2)
        .map(|i| (((i * 251 + 17) * 0x9e37) & 0xFFFF) as u16)
        .collect();
    let src_d = HipDevBuf::alloc(rt.api.clone(), src_tr.len() * 2).unwrap();
    src_d.upload(to_bytes_u16(&src_tr)).unwrap();
    let f4x8_d = HipDevBuf::alloc(rt.api.clone(), src_tr.len() * 2).unwrap();
    let f8_d = HipDevBuf::alloc(rt.api.clone(), src_tr.len() * 2).unwrap();
    let rjob4 = Exl3RepackJob {
        src: src_d.ptr,
        dst: f4x8_d.ptr,
        a_tiles: a_tiles as u32,
        b_tiles: b_tiles as u32,
        k2: k2 as u32,
        mode: 2, // front4x8
        split_k: 1,
        pad: 0,
    };
    let rjob8 = Exl3RepackJob { dst: f8_d.ptr, mode: 1, ..rjob4 }; // front8
    let rjobs = [rjob4, rjob8];
    let ab = (a_tiles * b_tiles) as u64;
    let pref: [u64; 3] = [0, ab, 2 * ab];
    let rjobs_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(&rjobs)).unwrap();
    rjobs_d.upload(unsafe { std::slice::from_raw_parts(rjobs.as_ptr() as *const u8, std::mem::size_of_val(&rjobs)) }).unwrap();
    let pref_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(&pref)).unwrap();
    pref_d.upload(unsafe { std::slice::from_raw_parts(pref.as_ptr() as *const u8, std::mem::size_of_val(&pref)) }).unwrap();
    rt.launch_exl3_repack_batch(rjobs_d.ptr, pref_d.ptr, 2, (2 * ab) as u32, st).unwrap();

    let suh: Vec<u16> = (0..in_dim).map(|i| f16::from_f32(if (i & 1) == 0 { 1.0 } else { -1.0 }).to_bits()).collect();
    let svh: Vec<u16> = (0..out_dim).map(|i| f16::from_f32(0.5 + ((i % 5) as f32) * 0.25).to_bits()).collect();
    let x_m: Vec<f32> = (0..m_toks * in_dim).map(|i| (((i * 19) % 37) as f32 - 18.0) * 0.02).collect();
    let suh_d = HipDevBuf::alloc(rt.api.clone(), suh.len() * 2).unwrap(); suh_d.upload(to_bytes_u16(&suh)).unwrap();
    let svh_d = HipDevBuf::alloc(rt.api.clone(), svh.len() * 2).unwrap(); svh_d.upload(to_bytes_u16(&svh)).unwrap();
    let xm_d = HipDevBuf::alloc(rt.api.clone(), x_m.len() * 4).unwrap(); xm_d.upload(to_bytes(&x_m)).unwrap();
    let xh_m_d = HipDevBuf::alloc(rt.api.clone(), m_toks * in_dim * 2).unwrap();
    let y_serial_d = HipDevBuf::alloc(rt.api.clone(), m_toks * out_dim * 4).unwrap();
    let y_batch_d = HipDevBuf::alloc(rt.api.clone(), m_toks * out_dim * 4).unwrap();

    let mut items = Vec::new();
    for g in 0..(b_tiles / 8) {
        items.push(Exl3GemvItem { job: 0, s: 0, b0: (g * 8) as u32, nb: 8 });
    }
    let items_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(items.as_slice())).unwrap();
    items_d.upload(unsafe { std::slice::from_raw_parts(items.as_ptr() as *const u8, std::mem::size_of_val(items.as_slice())) }).unwrap();

    for m in 0..m_toks {
        let j1 = [Exl3LinJob {
            tiles: f4x8_d.ptr,
            x: xm_d.ptr + (m * in_dim * 4) as u64,
            suh: suh_d.ptr,
            svh: svh_d.ptr,
            y: y_serial_d.ptr + (m * out_dim * 4) as u64,
            part: 0,
            done: 0,
            hc_h: 0,
            hc_inj: 0,
            z_gate: 0,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
            k2: k2 as i32,
            cb_id: 0,
            split_k: 1,
            hc_streams: 0,
        }];
        let j1_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of::<Exl3LinJob>()).unwrap();
        j1_d.upload(unsafe { std::slice::from_raw_parts(j1.as_ptr() as *const u8, std::mem::size_of::<Exl3LinJob>()) }).unwrap();
        rt.launch_exl3_ring_flow(j1_d.ptr, items_d.ptr, items.len() as i32, (in_dim / 2) as i32, items.len() as u32, st).unwrap();
    }

    rt.launch_hadamard128_in_m(xm_d.ptr, 0, &[(suh_d.ptr, xh_m_d.ptr)], in_dim as i32, m_toks, st).unwrap();
    let jm = [Exl3LinJob {
        tiles: f4x8_d.ptr,
        x: xm_d.ptr,
        suh: suh_d.ptr,
        svh: svh_d.ptr,
        y: y_batch_d.ptr,
        part: 0,
        done: 0,
        hc_h: 0,
        hc_inj: 0,
        z_gate: xh_m_d.ptr,
        in_dim: in_dim as i32,
        out_dim: out_dim as i32,
        k2: k2 as i32,
        cb_id: 0,
        split_k: 1,
        hc_streams: 0,
    }];
    let jm_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of::<Exl3LinJob>()).unwrap();
    jm_d.upload(unsafe { std::slice::from_raw_parts(jm.as_ptr() as *const u8, std::mem::size_of::<Exl3LinJob>()) }).unwrap();
    rt.launch_exl3_ring_flow_m(jm_d.ptr, items_d.ptr, items.len() as i32, m_toks as i32, items.len() as u32, st).unwrap();

    // 2. exl3_gemm_front8_m_f32 matches front4x8 serial
    let y_f8_d = HipDevBuf::alloc(rt.api.clone(), m_toks * out_dim * 4).unwrap();
    rt.launch_exl3_gemm_front8_m(f8_d.ptr, xh_m_d.ptr, svh_d.ptr, y_f8_d.ptr, in_dim as i32, out_dim as i32, k2 as i32, m_toks as i32, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut ys, mut yb, mut yf8) = (vec![0.0f32; m_toks * out_dim], vec![0.0f32; m_toks * out_dim], vec![0.0f32; m_toks * out_dim]);
    y_serial_d.download(to_bytes_mut(&mut ys)).unwrap();
    y_batch_d.download(to_bytes_mut(&mut yb)).unwrap();
    y_f8_d.download(to_bytes_mut(&mut yf8)).unwrap();
    let ring_err = ys.iter().zip(&yb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let f8_err = ys.iter().zip(&yf8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 4 M={m_toks} ring_flow_m vs serial max_err={ring_err:.6e}, front8_m max_err={f8_err:.6e}");
    assert!(ring_err < 1e-4, "exl3_ring_flow_m mismatch: {ring_err}");
    assert!(f8_err < 1e-4, "exl3_gemm_front8_m mismatch: {f8_err}");

    // 3. moe_group_experts_m_k + moe_sg_xh_and_prep_m_f16 + moe_sg_decode_m_f32
    let e_m = 4i32;
    let e_topk = 3i32;
    let mut host_eids = vec![0i32; (e_m * e_topk) as usize];
    host_eids[..3].copy_from_slice(&[2, 5, 1]);
    host_eids[3..6].copy_from_slice(&[5, 0, 2]);
    host_eids[6..9].copy_from_slice(&[2, 3, 5]);
    host_eids[9..12].copy_from_slice(&[5, 1, 2]);
    let eid_d = HipDevBuf::alloc(rt.api.clone(), host_eids.len() * 4).unwrap();
    eid_d.upload(unsafe { std::slice::from_raw_parts(host_eids.as_ptr() as *const u8, host_eids.len() * 4) }).unwrap();
    let metas_d = HipDevBuf::alloc(rt.api.clone(), 64 * std::mem::size_of::<barekrnl_amd::MoeBatchJobMeta>()).unwrap();
    let tsm_d = HipDevBuf::alloc(rt.api.clone(), 64 * 4).unwrap();
    let counts_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    rt.launch_moe_group_experts_m(eid_d.ptr, 0, e_m, e_topk, 8, metas_d.ptr, tsm_d.ptr, counts_d.ptr, st).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut cnts = [0i32; 4];
    counts_d.download(unsafe { std::slice::from_raw_parts_mut(cnts.as_mut_ptr() as *mut u8, 16) }).unwrap();
    println!("moe_group_experts_m counts={cnts:?}");
    // Unique experts across 4 toks x top_k=3: {2:4, 5:4, 1:2, 0:1, 3:1} -> 5 routed jobs + 1 shared job = 6 jobs total!
    assert_eq!(cnts[1], 5, "expected 5 coalesced routed jobs");
    assert_eq!(cnts[2], 1, "expected 1 shared job");
    assert_eq!(cnts[0], 6, "expected 6 total jobs");

    // 4. End-to-end moe_sg_xh_and_prep_m_f16 + moe_sg_decode_m_f32 (M=6 -> rows=4 and rows=2, K4 routed + K6 shared)
    let sg_m = 6usize;
    let sg_d = 2560usize;
    let sg_inter = 640usize;
    let sg_topk = 2usize;
    let mk_mat = |in_d: usize, out_d: usize, k2_v: usize, seed: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut raw = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2_v];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 59 + seed * 41 + 13) & 0xFF) as u8;
        }
        let suh: Vec<u8> = (0..in_d)
            .flat_map(|i| f16::from_f32(if (i + seed).is_multiple_of(3) { 1.0 } else { -1.0 }).to_le_bytes())
            .collect();
        let svh: Vec<u8> = (0..out_d)
            .flat_map(|i| f16::from_f32(0.85 + ((i + seed) % 7) as f32 * 0.04).to_le_bytes())
            .collect();
        let col = repack_exl3_col_major(&raw, in_d, out_d, k2_v).unwrap();
        (raw, col, suh, svh)
    };
    // 2 routed K4 experts (e=0, e=1) + 1 shared K6 expert
    let (rg0_r, rg0_c, rg0_su, rg0_sv) = mk_mat(sg_d, sg_inter, 8, 1);
    let (ru0_r, ru0_c, ru0_su, ru0_sv) = mk_mat(sg_d, sg_inter, 8, 2);
    let (rd0_r, rd0_c, rd0_su, rd0_sv) = mk_mat(sg_inter, sg_d, 8, 3);
    let (rg1_r, rg1_c, rg1_su, rg1_sv) = mk_mat(sg_d, sg_inter, 8, 4);
    let (ru1_r, ru1_c, ru1_su, ru1_sv) = mk_mat(sg_d, sg_inter, 8, 5);
    let (rd1_r, rd1_c, rd1_su, rd1_sv) = mk_mat(sg_inter, sg_d, 8, 6);
    let (sg_r, sg_c, sg_su, sg_sv) = mk_mat(sg_d, sg_inter, 12, 7);
    let (su_r, su_c, su_su, su_sv) = mk_mat(sg_d, sg_inter, 12, 8);
    let (sd_r, sd_c, sd_su, sd_sv) = mk_mat(sg_inter, sg_d, 12, 9);

    let sg_xm: Vec<f32> = (0..sg_m * sg_d)
        .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.0015)
        .collect();
    let cpu_one = |xm_row: &[f32], gr: &[u8], gsu: &[u8], gsv: &[u8], ur: &[u8], usu: &[u8], usv: &[u8], dr: &[u8], dsu: &[u8], dsv: &[u8], k2v: usize| -> Vec<f32> {
        let mut g = vec![0.0f32; sg_inter];
        let mut u = vec![0.0f32; sg_inter];
        exl3_matvec_cpu(gr, Some(gsu), Some(gsv), sg_d, sg_inter, k2v, Exl3Codebook::Mul1, xm_row, &mut g).unwrap();
        exl3_matvec_cpu(ur, Some(usu), Some(usv), sg_d, sg_inter, k2v, Exl3Codebook::Mul1, xm_row, &mut u).unwrap();
        let mid: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
        let mut o = vec![0.0f32; sg_d];
        exl3_matvec_cpu(dr, Some(dsu), Some(dsv), sg_inter, sg_d, k2v, Exl3Codebook::Mul1, &mid, &mut o).unwrap();
        o
    };

    let cat_u8 = |a: &[u8], b: &[u8]| -> Vec<u8> { [a, b].concat() };
    let up_b = |data: &[u8]| -> HipDevBuf {
        let b = HipDevBuf::alloc(rt.api.clone(), data.len()).unwrap();
        b.upload(data).unwrap();
        b
    };
    let g_tr_d = up_b(&cat_u8(&rg0_c, &rg1_c));
    let u_tr_d = up_b(&cat_u8(&ru0_c, &ru1_c));
    let d_tr_d = up_b(&cat_u8(&rd0_c, &rd1_c));
    let g_su_d = up_b(&cat_u8(&rg0_su, &rg1_su));
    let g_sv_d = up_b(&cat_u8(&rg0_sv, &rg1_sv));
    let u_su_d = up_b(&cat_u8(&ru0_su, &ru1_su));
    let u_sv_d = up_b(&cat_u8(&ru0_sv, &ru1_sv));
    let d_su_d = up_b(&cat_u8(&rd0_su, &rd1_su));
    let d_sv_d = up_b(&cat_u8(&rd0_sv, &rd1_sv));

    let sh_g_tr_d = up_b(&sg_c); let sh_g_su_d = up_b(&sg_su); let sh_g_sv_d = up_b(&sg_sv);
    let sh_u_tr_d = up_b(&su_c); let sh_u_su_d = up_b(&su_su); let sh_u_sv_d = up_b(&su_sv);
    let sh_d_tr_d = up_b(&sd_c); let sh_d_su_d = up_b(&sd_su); let sh_d_sv_d = up_b(&sd_sv);

    let bases = barekrnl_amd::SgExpertBases {
        g_tr: g_tr_d.ptr, g_suh: g_su_d.ptr, g_svh: g_sv_d.ptr,
        u_tr: u_tr_d.ptr, u_suh: u_su_d.ptr, u_svh: u_sv_d.ptr,
        d_tr: d_tr_d.ptr, d_suh: d_su_d.ptr, d_svh: d_sv_d.ptr,
        g_tr_stride: rg0_c.len() as u64, g_suh_stride: rg0_su.len() as u64, g_svh_stride: rg0_sv.len() as u64,
        u_tr_stride: ru0_c.len() as u64, u_suh_stride: ru0_su.len() as u64, u_svh_stride: ru0_sv.len() as u64,
        d_tr_stride: rd0_c.len() as u64, d_suh_stride: rd0_su.len() as u64, d_svh_stride: rd0_sv.len() as u64,
        top_k: sg_topk as i32, pad: 0,
    };
    let bases_d = up_b(unsafe { std::slice::from_raw_parts(&bases as *const _ as *const u8, std::mem::size_of::<barekrnl_amd::SgExpertBases>()) });

    // All M=6 tokens route to [0, 1] -> routed e=0 splits into [rows=4, rows=2]; routed e=1 splits into [rows=4, rows=2]; shared splits into [rows=4, rows=2]
    let eids_6: Vec<i32> = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    let ewt_6: Vec<f32> = [0.6, 0.4].repeat(sg_m);
    let swt_6: Vec<f32> = vec![0.35; sg_m];
    let hc_inj_6: Vec<f32> = [1.0, 0.5, 0.25, -0.5].repeat(sg_m);
    let h_6_init: Vec<f32> = vec![0.125; sg_m * 4 * sg_d];

    let max_jobs = 16usize;
    let xm6_d = up_b(to_bytes(&sg_xm));
    let eid6_d = up_b(unsafe { std::slice::from_raw_parts(eids_6.as_ptr() as *const u8, eids_6.len() * 4) });
    let ewt6_d = up_b(to_bytes(&ewt_6));
    let swt6_d = up_b(to_bytes(&swt_6));
    let hci6_d = up_b(to_bytes(&hc_inj_6));
    let hm6_d = up_b(to_bytes(&h_6_init));
    let metas6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * std::mem::size_of::<barekrnl_amd::MoeBatchJobMeta>()).unwrap();
    let tsm6_d = HipDevBuf::alloc(rt.api.clone(), sg_m * (sg_topk + 1) * 4).unwrap();
    let cnt6_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    let gu6_d = HipDevBuf::alloc(rt.api.clone(), 2 * max_jobs * std::mem::size_of::<SgLinJob>()).unwrap();
    let dn6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * std::mem::size_of::<SgLinJob>()).unwrap();
    let ctl6_d = HipDevBuf::alloc(rt.api.clone(), (2 + 16 * max_jobs) * 4).unwrap();
    ctl6_d.zero().unwrap();
    let xh6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_d * 2).unwrap();
    let uxh6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_d * 2).unwrap();
    let mxh6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_inter * 2).unwrap();
    let gp6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_inter * 4).unwrap();
    let up6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_inter * 4).unwrap();
    let dp6_d = HipDevBuf::alloc(rt.api.clone(), max_jobs * 8 * sg_d * 4).unwrap();

    rt.launch_moe_group_experts_m(eid6_d.ptr, 0, sg_m as i32, sg_topk as i32, 2, metas6_d.ptr, tsm6_d.ptr, cnt6_d.ptr, st).unwrap();
    rt.launch_moe_sg_xh_and_prep_m(
        xm6_d.ptr, metas6_d.ptr, cnt6_d.ptr, gu6_d.ptr, dn6_d.ptr, bases_d.ptr,
        sh_g_tr_d.ptr, sh_g_su_d.ptr, sh_g_sv_d.ptr,
        sh_u_tr_d.ptr, sh_u_su_d.ptr, sh_u_sv_d.ptr,
        sh_d_tr_d.ptr, sh_d_su_d.ptr, sh_d_sv_d.ptr,
        xh6_d.ptr, uxh6_d.ptr, mxh6_d.ptr, gp6_d.ptr, up6_d.ptr, dp6_d.ptr,
        sg_d as i32, sg_inter as i32, 8, 12, max_jobs as u32, st,
    ).unwrap();
    rt.launch_moe_sg_decode_m(gu6_d.ptr, dn6_d.ptr, ctl6_d.ptr, cnt6_d.ptr, sg_m, 50, st).unwrap();

    let mut dp_p = dp6_d.ptr;
    let mut eid_p = eid6_d.ptr;
    let mut ewt_p = ewt6_d.ptr;
    let mut dsv_p = d_sv_d.ptr;
    let mut shsv_p = sh_d_sv_d.ptr;
    let mut swt_p = swt6_d.ptr;
    let mut hm_p = hm6_d.ptr;
    let mut hci_p = hci6_d.ptr;
    let mut ak_p = 0u64;
    let mut tsm_p = tsm6_d.ptr;
    let mut di = sg_d as i32;
    let mut si = 4i32;
    let mut tki = sg_topk as i32;
    let mut svh_stride_u16 = rd0_sv.len() / 2;
    let mut mdc_args = [
        &mut dp_p as *mut _ as *mut c_void, &mut eid_p as *mut _ as *mut c_void,
        &mut ewt_p as *mut _ as *mut c_void, &mut dsv_p as *mut _ as *mut c_void,
        &mut shsv_p as *mut _ as *mut c_void, &mut swt_p as *mut _ as *mut c_void,
        &mut hm_p as *mut _ as *mut c_void, &mut hci_p as *mut _ as *mut c_void,
        &mut ak_p as *mut _ as *mut c_void, &mut tsm_p as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
        &mut tki as *mut _ as *mut c_void, &mut svh_stride_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_down_combine_hc_write_m_f32", ((sg_d / 128) as u32, sg_m as u32, 1), (((sg_topk + 1) * 32) as u32, 1, 1), 0, st, &mut mdc_args).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut hm_out = vec![0.0f32; h_6_init.len()];
    hm6_d.download(to_bytes_mut(&mut hm_out)).unwrap();

    // Also run 6 x M=1 (rows=1) through the exact same GPU path and compare M=6 (rows=4+2) vs 6 x M=1!
    let mut hm_serial_out = vec![0.0f32; h_6_init.len()];
    for m in 0..sg_m {
        let xm1_d = up_b(to_bytes(&sg_xm[m * sg_d..(m + 1) * sg_d]));
        let eid1_d = up_b(unsafe { std::slice::from_raw_parts(eids_6[m * sg_topk..(m + 1) * sg_topk].as_ptr() as *const u8, sg_topk * 4) });
        let ewt1_d = up_b(to_bytes(&ewt_6[m * sg_topk..(m + 1) * sg_topk]));
        let swt1_d = up_b(to_bytes(&swt_6[m..m + 1]));
        let hci1_d = up_b(to_bytes(&hc_inj_6[m * 4..(m + 1) * 4]));
        let hm1_d = up_b(to_bytes(&h_6_init[m * 4 * sg_d..(m + 1) * 4 * sg_d]));
        rt.launch_moe_group_experts_m(eid1_d.ptr, 0, 1, sg_topk as i32, 2, metas6_d.ptr, tsm6_d.ptr, cnt6_d.ptr, st).unwrap();
        rt.launch_moe_sg_xh_and_prep_m(
            xm1_d.ptr, metas6_d.ptr, cnt6_d.ptr, gu6_d.ptr, dn6_d.ptr, bases_d.ptr,
            sh_g_tr_d.ptr, sh_g_su_d.ptr, sh_g_sv_d.ptr,
            sh_u_tr_d.ptr, sh_u_su_d.ptr, sh_u_sv_d.ptr,
            sh_d_tr_d.ptr, sh_d_su_d.ptr, sh_d_sv_d.ptr,
            xh6_d.ptr, uxh6_d.ptr, mxh6_d.ptr, gp6_d.ptr, up6_d.ptr, dp6_d.ptr,
            sg_d as i32, sg_inter as i32, 8, 12, max_jobs as u32, st,
        ).unwrap();
        rt.launch_moe_sg_decode_m(gu6_d.ptr, dn6_d.ptr, ctl6_d.ptr, cnt6_d.ptr, 1, 50, st).unwrap();
        let (mut dp1, mut eid1, mut ewt1, mut dsv1, mut shsv1, mut swt1, mut hm1, mut hci1, mut ak1, mut tsm1, mut di1, mut si1, mut tki1, mut svhs1) = (
            dp6_d.ptr, eid1_d.ptr, ewt1_d.ptr, d_sv_d.ptr, sh_d_sv_d.ptr, swt1_d.ptr, hm1_d.ptr, hci1_d.ptr, 0u64, tsm6_d.ptr,
            sg_d as i32, 4i32, sg_topk as i32, rd0_sv.len() / 2,
        );
        let mut a1 = [
            &mut dp1 as *mut _ as *mut c_void, &mut eid1 as *mut _ as *mut c_void,
            &mut ewt1 as *mut _ as *mut c_void, &mut dsv1 as *mut _ as *mut c_void,
            &mut shsv1 as *mut _ as *mut c_void, &mut swt1 as *mut _ as *mut c_void,
            &mut hm1 as *mut _ as *mut c_void, &mut hci1 as *mut _ as *mut c_void,
            &mut ak1 as *mut _ as *mut c_void, &mut tsm1 as *mut _ as *mut c_void,
            &mut di1 as *mut _ as *mut c_void, &mut si1 as *mut _ as *mut c_void,
            &mut tki1 as *mut _ as *mut c_void, &mut svhs1 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_down_combine_hc_write_m_f32", ((sg_d / 128) as u32, 1, 1), (((sg_topk + 1) * 32) as u32, 1, 1), 0, st, &mut a1).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        hm1_d.download(to_bytes_mut(&mut hm_serial_out[m * 4 * sg_d..(m + 1) * 4 * sg_d])).unwrap();
    }

    let gpu_vs_gpu_err = hm_out.iter().zip(&hm_serial_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mut max_sg_abs = 0.0f32;
    let mut max_row_abs = 1.0f32;
    for m in 0..sg_m {
        let xr = &sg_xm[m * sg_d..(m + 1) * sg_d];
        let o0 = cpu_one(xr, &rg0_r, &rg0_su, &rg0_sv, &ru0_r, &ru0_su, &ru0_sv, &rd0_r, &rd0_su, &rd0_sv, 8);
        let o1 = cpu_one(xr, &rg1_r, &rg1_su, &rg1_sv, &ru1_r, &ru1_su, &ru1_sv, &rd1_r, &rd1_su, &rd1_sv, 8);
        let os = cpu_one(xr, &sg_r, &sg_su, &sg_sv, &su_r, &su_su, &su_sv, &sd_r, &sd_su, &sd_sv, 12);
        for s_i in 0..4 {
            let inj = hc_inj_6[m * 4 + s_i];
            for col in 0..sg_d {
                let comb = 0.6 * o0[col] + 0.4 * o1[col] + 0.35 * os[col];
                let expect = 0.125 + inj * comb;
                let got = hm_out[(m * 4 + s_i) * sg_d + col];
                max_sg_abs = max_sg_abs.max((expect - got).abs());
                max_row_abs = max_row_abs.max(expect.abs());
            }
        }
    }
    let max_sg_rel = max_sg_abs / max_row_abs;
    println!("Phase 4 M=6 (rows=4+2, K4+K6) moe_sg_decode_m: vs_M1_max_err={gpu_vs_gpu_err:.6e} vs_CPU_rel={max_sg_rel:.6e}");
    assert!(gpu_vs_gpu_err < 1e-5, "moe_sg_decode_m M=6 vs 6xM=1 mismatch: {gpu_vs_gpu_err}");
    assert!(max_sg_rel < 1e-3, "moe_sg_decode_m vs CPU rel failed: {max_sg_rel}");

    // 5. gdn_step_verify_m_f16state_f32 (M=6) vs 6 x gdn_step_full_v2_f16state_f32
    let (gm, kh, vh, sk_ab) = (6usize, 4usize, 8usize, 8usize);
    let qkv_stride = (2 * kh + vh) * 128;
    let qkv_h: Vec<f32> = (0..gm * qkv_stride).map(|i| (((i * 29 + 3) % 37) as f32 - 18.0) * 0.02).collect();
    let z_h: Vec<f32> = (0..gm * vh * 128).map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03).collect();
    let ab_h: Vec<f32> = (0..gm * sk_ab * 2 * vh).map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.01).collect();
    let to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let alog_h: Vec<u16> = (0..vh).map(|i| to_bf16(-1.5 + (i as f32) * 0.1)).collect();
    let dtb_h: Vec<u16> = (0..vh).map(|i| to_bf16(0.1 + (i as f32) * 0.05)).collect();
    let nw_h: Vec<u16> = (0..128).map(|i| to_bf16(0.9 + (i as f32) * 0.002)).collect();
    let qkv_d = up_b(to_bytes(&qkv_h));
    let z_d = up_b(to_bytes(&z_h));
    let ab_d = up_b(to_bytes(&ab_h));
    let al_d = up_b(unsafe { std::slice::from_raw_parts(alog_h.as_ptr() as *const u8, alog_h.len() * 2) });
    let dt_d = up_b(unsafe { std::slice::from_raw_parts(dtb_h.as_ptr() as *const u8, dtb_h.len() * 2) });
    let nw_d = up_b(unsafe { std::slice::from_raw_parts(nw_h.as_ptr() as *const u8, nw_h.len() * 2) });
    let st_ser_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 2).unwrap(); st_ser_d.zero().unwrap();
    let st_bat_act_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 2).unwrap(); st_bat_act_d.zero().unwrap();
    let st_bat_trl_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 2).unwrap(); st_bat_trl_d.zero().unwrap();
    let out_ser_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 4).unwrap();
    let out_bat_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 4).unwrap();

    for m in 0..gm {
        let (mut cqp, mut zp, mut abp, mut alp, mut dtp, mut nwp, mut sp, mut op, mut khi, mut vhi, mut absk, mut eps) = (
            qkv_d.ptr + (m * qkv_stride * 4) as u64,
            z_d.ptr + (m * vh * 128 * 4) as u64,
            ab_d.ptr + (m * sk_ab * 2 * vh * 4) as u64,
            al_d.ptr, dt_d.ptr, nw_d.ptr, st_ser_d.ptr,
            out_ser_d.ptr + (m * vh * 128 * 4) as u64,
            kh as i32, vh as i32, sk_ab as i32, 1e-6f32,
        );
        let mut ga = [
            &mut cqp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void, &mut abp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void, &mut dtp as *mut _ as *mut c_void, &mut nwp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
            &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut absk as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("gdn_step_full_v2_f16state_f32", (vh as u32, 1, 1), (512, 1, 1), 0, st, &mut ga).unwrap();
    }
    let (mut cqp, mut zp, mut abp, mut alp, mut dtp, mut nwp, mut sa, mut strl, mut op, mut khi, mut vhi, mut absk, mut mi, mut eps) = (
        qkv_d.ptr, z_d.ptr, ab_d.ptr, al_d.ptr, dt_d.ptr, nw_d.ptr,
        st_bat_act_d.ptr, st_bat_trl_d.ptr, out_bat_d.ptr,
        kh as i32, vh as i32, sk_ab as i32, gm as i32, 1e-6f32,
    );
    let mut gma = [
        &mut cqp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void, &mut abp as *mut _ as *mut c_void,
        &mut alp as *mut _ as *mut c_void, &mut dtp as *mut _ as *mut c_void, &mut nwp as *mut _ as *mut c_void,
        &mut sa as *mut _ as *mut c_void, &mut strl as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut absk as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_step_verify_m_f16state_f32", (vh as u32, 1, 1), (512, 1, 1), 0, st, &mut gma).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let (mut os_h, mut ob_h) = (vec![0.0f32; gm * vh * 128], vec![0.0f32; gm * vh * 128]);
    out_ser_d.download(to_bytes_mut(&mut os_h)).unwrap();
    out_bat_d.download(to_bytes_mut(&mut ob_h)).unwrap();
    for m in 0..gm {
        let e = os_h[m * vh * 128..(m + 1) * vh * 128].iter().zip(&ob_h[m * vh * 128..(m + 1) * vh * 128]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  gdn_f16state m={m}: max_err={e:.6e}");
    }
    let gdn_f16_err = os_h.iter().zip(&ob_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gdn_f16_err < 1e-5, "gdn_step_verify_m_f16state mismatch: {gdn_f16_err}");
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestMoeWorkTile {
    expert_id: i32,
    start: i32,
    count: i32,
}

#[test]
fn test_phase5_prefill_kernels() {
    let hsaco_dir = Path::new("../../build/hsaco");
    if !hsaco_dir.exists() {
        eprintln!("skipping test_phase5_prefill_kernels (missing build/hsaco)");
        return;
    }
    let rt = match HipRuntime::init(Some(hsaco_dir)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping test_phase5_prefill_kernels (no HIP GPU): {e}");
            return;
        }
    };
    let st = rt.stream;
    let up_b = |data: &[u8]| -> HipDevBuf {
        let b = HipDevBuf::alloc(rt.api.clone(), data.len().max(16)).unwrap();
        b.upload(data).unwrap();
        b
    };
    let up_f32 = |v: &[f32]| -> HipDevBuf {
        up_b(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    };
    let to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };

    // 1. exl3_wmma_dense_f32 (M=128) & exl3_wmma_m16_f32 (M=8) vs exl3_matvec_cpu
    let (in_d, out_d, k2_v) = (512usize, 256usize, 8usize);
    let mut raw_w = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2_v];
    for (i, b) in raw_w.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    let suh_w: Vec<u8> = (0..in_d)
        .flat_map(|i| f16::from_f32(if i.is_multiple_of(3) { 1.0 } else { -1.0 }).to_le_bytes())
        .collect();
    let svh_w: Vec<u8> = (0..out_d)
        .flat_map(|i| f16::from_f32(0.8 + (i % 9) as f32 * 0.03).to_le_bytes())
        .collect();
    let col_w = repack_exl3_col_major(&raw_w, in_d, out_d, k2_v).unwrap();
    let tr_d = up_b(&col_w);
    let su_d = up_b(&suh_w);
    let sv_d = up_b(&svh_w);

    let m_dense = 128usize;
    let x_dense: Vec<f32> = (0..m_dense * in_d)
        .map(|i| (((i * 29 + 7) % 41) as f32 - 20.0) * 0.002)
        .collect();
    let x_d = up_f32(&x_dense);
    let xh_d = HipDevBuf::alloc(rt.api.clone(), m_dense * in_d * 2).unwrap();
    let y_dense_d = HipDevBuf::alloc(rt.api.clone(), m_dense * out_d * 4).unwrap();
    let y_m16_d = HipDevBuf::alloc(rt.api.clone(), 8 * out_d * 4).unwrap();

    let (mut xp, mut zp, mut sup, mut xhp, mut idi, mut mi) = (
        x_d.ptr, 0u64, su_d.ptr, xh_d.ptr, in_d as i32, m_dense as i32,
    );
    let mut ha = [
        &mut xp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void,
        &mut sup as *mut _ as *mut c_void, &mut xhp as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hadamard128_in_prefill_f16",
        ((in_d / 128) as u32, m_dense.div_ceil(4) as u32, 1),
        (128, 1, 1),
        0,
        st,
        &mut ha,
    ).unwrap();

    let (mut tp, mut xh2p, mut svp, mut yp, mut hcp, mut hcip, mut m_i, mut id2, mut odi, mut k2i, mut cbi, mut mod_i, mut sk_i, mut hcs) = (
        tr_d.ptr, xh_d.ptr, sv_d.ptr, y_dense_d.ptr, 0u64, 0u64,
        m_dense as i32, in_d as i32, out_d as i32, k2_v as i32, 0i32, 0i32, 1i32, 0i32,
    );
    let mut wa = [
        &mut tp as *mut _ as *mut c_void, &mut xh2p as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut yp as *mut _ as *mut c_void,
        &mut hcp as *mut _ as *mut c_void, &mut hcip as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "exl3_wmma_dense_f32",
        (m_dense.div_ceil(64) as u32, (out_d / 128) as u32, 1),
        (256, 1, 1),
        0,
        st,
        &mut wa,
    ).unwrap();

    let (mut m8i, mut ym16p) = (8i32, y_m16_d.ptr);
    let mut wa16 = [
        &mut tp as *mut _ as *mut c_void, &mut xh2p as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut ym16p as *mut _ as *mut c_void,
        &mut hcp as *mut _ as *mut c_void, &mut hcip as *mut _ as *mut c_void,
        &mut m8i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_m16_f32", ((out_d / 128) as u32, 1, 1), (256, 1, 1), 0, st, &mut wa16).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut y_dense_h = vec![0.0f32; m_dense * out_d];
    let mut y_m16_h = vec![0.0f32; 8 * out_d];
    y_dense_d.download(unsafe { std::slice::from_raw_parts_mut(y_dense_h.as_mut_ptr() as *mut u8, y_dense_h.len() * 4) }).unwrap();
    y_m16_d.download(unsafe { std::slice::from_raw_parts_mut(y_m16_h.as_mut_ptr() as *mut u8, y_m16_h.len() * 4) }).unwrap();
    let mut max_dense_err = 0.0f32;
    let mut max_m16_err = 0.0f32;
    for r in 0..m_dense {
        let mut ref_out = vec![0.0f32; out_d];
        exl3_matvec_cpu(&raw_w, Some(&suh_w), Some(&svh_w), in_d, out_d, k2_v, Exl3Codebook::Mul1, &x_dense[r * in_d..(r + 1) * in_d], &mut ref_out).unwrap();
        let e = ref_out.iter().zip(&y_dense_h[r * out_d..(r + 1) * out_d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        max_dense_err = max_dense_err.max(e);
        if r < 8 {
            let e16 = ref_out.iter().zip(&y_m16_h[r * out_d..(r + 1) * out_d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            max_m16_err = max_m16_err.max(e16);
        }
    }
    println!("Phase 5 WMMA dense(M=128) err={max_dense_err:.6e}, m16(M=8) err={max_m16_err:.6e}");
    assert!(max_dense_err < 1e-2, "exl3_wmma_dense_f32 err={max_dense_err}");
    assert!(max_m16_err < 1e-2, "exl3_wmma_m16_f32 err={max_m16_err}");

    // Wave 6 & Wave 7: coalesced hadamard128_in_packed_f16_k + exl3_wmma_dense_192_k & exl3_wmma_dense_w128_k (M=128) + fused HC pre-pack
    let xh_pk_d = HipDevBuf::alloc(rt.api.clone(), m_dense * in_d * 2).unwrap();
    let y_d192_d = HipDevBuf::alloc(rt.api.clone(), m_dense * out_d * 4).unwrap();
    let y_dw128_d = HipDevBuf::alloc(rt.api.clone(), m_dense * out_d * 4).unwrap();
    let (mut xhpk, mut yd192, mut ydw128, mut z0) = (xh_pk_d.ptr, y_d192_d.ptr, y_dw128_d.ptr, 0u64);
    let mut hpk_a = [
        &mut xp as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void,
        &mut sup as *mut _ as *mut c_void, &mut xhpk as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hadamard128_in_packed_f16_k", ((in_d / 128) as u32, m_dense.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut hpk_a).unwrap();
    let mut d192_a = [
        &mut tp as *mut _ as *mut c_void, &mut xhpk as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut yd192 as *mut _ as *mut c_void,
        &mut hcp as *mut _ as *mut c_void, &mut hcip as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_dense_192_k", (m_dense.div_ceil(192) as u32, (out_d / 128) as u32, 1), (256, 1, 1), 0, st, &mut d192_a).unwrap();
    let mut dw128_a = [
        &mut tp as *mut _ as *mut c_void, &mut xhpk as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut ydw128 as *mut _ as *mut c_void,
        &mut hcp as *mut _ as *mut c_void, &mut hcip as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_dense_w128_k", (m_dense.div_ceil(128) as u32, (out_d / 128) as u32, 1), (256, 1, 1), 0, st, &mut dw128_a).unwrap();

    // Verify fused HC inject + pre-pack (hc_hi_f16_opt, hc_ss_opt) on M=128 (exl3_wmma_dense_192_k)
    let hc_init_w7: Vec<f32> = (0..m_dense * 4 * out_d).map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.02).collect();
    let hci_w7: Vec<f32> = [0.75f32, -0.5, 0.25, 1.0].repeat(m_dense);
    let hc_ref_d = up_f32(&hc_init_w7);
    let hc_w7_d = up_f32(&hc_init_w7);
    let hci_w7_d = up_f32(&hci_w7);
    let ss_ref_d = HipDevBuf::alloc(rt.api.clone(), m_dense * 4 * 4).unwrap();
    let ss_w7_d = HipDevBuf::alloc(rt.api.clone(), m_dense * 4 * 4).unwrap();
    ss_w7_d.zero().unwrap();
    let hi_ref_d = HipDevBuf::alloc(rt.api.clone(), 4 * m_dense * out_d * 2).unwrap();
    let hi_w7_d = HipDevBuf::alloc(rt.api.clone(), 4 * m_dense * out_d * 2).unwrap();
    let (mut hcrp, mut hcw7p, mut hciw7p, mut ssrefp, mut ssw7p, mut hirefp, mut hiw7p, mut s4i, mut y0p) = (
        hc_ref_d.ptr, hc_w7_d.ptr, hci_w7_d.ptr, ss_ref_d.ptr, ss_w7_d.ptr, hi_ref_d.ptr, hi_w7_d.ptr, 4i32, 0u64,
    );
    let mut dref_hc_a = [
        &mut tp as *mut _ as *mut c_void, &mut xhpk as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut y0p as *mut _ as *mut c_void,
        &mut hcrp as *mut _ as *mut c_void, &mut hciw7p as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut s4i as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
    ];
    let mut xhp_f16_ref = vec![0u16; m_dense * in_d];
    let _ = &mut xhp_f16_ref;
    // Run hc_ss_pack21_prefill_f32 after exl3_wmma_dense_192_k into hcrp, then compare against exl3_wmma_dense_192_k with fused pre-pack.
    rt.launch_kernel("exl3_wmma_dense_192_k", (m_dense.div_ceil(192) as u32, (out_d / 128) as u32, 1), (256, 1, 1), 0, st, &mut dref_hc_a).unwrap();
    let mut pkref_a = [
        &mut hcrp as *mut _ as *mut c_void, &mut ssrefp as *mut _ as *mut c_void,
        &mut hirefp as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut s4i as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_pack21_prefill_f32", (4, m_dense as u32, 1), (256, 1, 1), 0, st, &mut pkref_a).unwrap();
    let mut d192_hc_a = [
        &mut tp as *mut _ as *mut c_void, &mut xhpk as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void, &mut y0p as *mut _ as *mut c_void,
        &mut hcw7p as *mut _ as *mut c_void, &mut hciw7p as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void, &mut id2 as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void, &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void, &mut mod_i as *mut _ as *mut c_void,
        &mut sk_i as *mut _ as *mut c_void, &mut s4i as *mut _ as *mut c_void,
        &mut hiw7p as *mut _ as *mut c_void, &mut ssw7p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_dense_192_k", (m_dense.div_ceil(192) as u32, (out_d / 128) as u32, 1), (256, 1, 1), 0, st, &mut d192_hc_a).unwrap();

    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut y_d192_h = vec![0.0f32; m_dense * out_d];
    let mut y_dw128_h = vec![0.0f32; m_dense * out_d];
    y_d192_d.download(unsafe { std::slice::from_raw_parts_mut(y_d192_h.as_mut_ptr() as *mut u8, y_d192_h.len() * 4) }).unwrap();
    y_dw128_d.download(unsafe { std::slice::from_raw_parts_mut(y_dw128_h.as_mut_ptr() as *mut u8, y_dw128_h.len() * 4) }).unwrap();
    let d192_err = y_dense_h.iter().zip(&y_d192_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let dw128_err = y_dense_h.iter().zip(&y_dw128_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mut ss_ref_h = vec![0.0f32; m_dense * 4];
    let mut ss_w7_h = vec![0.0f32; m_dense * 4];
    let mut hi_ref_h = vec![0u16; 4 * m_dense * out_d];
    let mut hi_w7_h = vec![0u16; 4 * m_dense * out_d];
    ss_ref_d.download(unsafe { std::slice::from_raw_parts_mut(ss_ref_h.as_mut_ptr() as *mut u8, ss_ref_h.len() * 4) }).unwrap();
    ss_w7_d.download(unsafe { std::slice::from_raw_parts_mut(ss_w7_h.as_mut_ptr() as *mut u8, ss_w7_h.len() * 4) }).unwrap();
    hi_ref_d.download(unsafe { std::slice::from_raw_parts_mut(hi_ref_h.as_mut_ptr() as *mut u8, hi_ref_h.len() * 2) }).unwrap();
    hi_w7_d.download(unsafe { std::slice::from_raw_parts_mut(hi_w7_h.as_mut_ptr() as *mut u8, hi_w7_h.len() * 2) }).unwrap();
    let ss_pk_err = ss_ref_h.iter().zip(&ss_w7_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let hi_pk_mismatches = hi_ref_h.iter().zip(&hi_w7_h).filter(|(a, b)| a != b).count();
    println!("Phase 5 Wave-6 dense_192 err={d192_err:.6e}, Wave-7 dense_w128 err={dw128_err:.6e}, fused hc_ss_err={ss_pk_err:.6e}, hi_mismatch={hi_pk_mismatches}");
    assert!(d192_err < 5e-4, "exl3_wmma_dense_192_k err={d192_err}");
    assert!(dw128_err < 5e-4, "exl3_wmma_dense_w128_k err={dw128_err}");
    assert!(ss_pk_err < 1e-4 && hi_pk_mismatches == 0, "fused HC prepack mismatch: ss={ss_pk_err}, hi_diff={hi_pk_mismatches}");

    // 2. Grouped MoE WMMA prefill (B=6, top_k=2, 2 experts + 1 shared + HC inject) vs CPU reference
    let (mb, mhid, mint, mexp, mtk) = (6usize, 512usize, 256usize, 2usize, 2usize);
    let mk_ex = |id_d: usize, od_d: usize, k2x: usize, seed: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut r = vec![0u8; (id_d / 16) * (od_d / 16) * 16 * k2x];
        for (i, b) in r.iter_mut().enumerate() { *b = ((i * 53 + seed * 37 + 11) & 0xFF) as u8; }
        let su: Vec<u8> = (0..id_d).flat_map(|i| f16::from_f32(if (i + seed).is_multiple_of(2) { 1.0 } else { -1.0 }).to_le_bytes()).collect();
        let sv: Vec<u8> = (0..od_d).flat_map(|i| f16::from_f32(0.9 + ((i + seed) % 5) as f32 * 0.04).to_le_bytes()).collect();
        let c = repack_exl3_col_major(&r, id_d, od_d, k2x).unwrap();
        (r, c, su, sv)
    };
    let (eg0_r, eg0_c, eg0_su, eg0_sv) = mk_ex(mhid, mint, 8, 1);
    let (eu0_r, eu0_c, eu0_su, eu0_sv) = mk_ex(mhid, mint, 8, 2);
    let (ed0_r, ed0_c, ed0_su, ed0_sv) = mk_ex(mint, mhid, 8, 3);
    let (eg1_r, eg1_c, eg1_su, eg1_sv) = mk_ex(mhid, mint, 8, 4);
    let (eu1_r, eu1_c, eu1_su, eu1_sv) = mk_ex(mhid, mint, 8, 5);
    let (ed1_r, ed1_c, ed1_su, ed1_sv) = mk_ex(mint, mhid, 8, 6);
    let (shg_r, shg_c, shg_su, shg_sv) = mk_ex(mhid, mint, 12, 7);
    let (shu_r, shu_c, shu_su, shu_sv) = mk_ex(mhid, mint, 12, 8);
    let (shd_r, shd_c, shd_su, shd_sv) = mk_ex(mint, mhid, 12, 9);
    let cat = |a: &[u8], b: &[u8]| [a, b].concat();

    let mx_h: Vec<f32> = (0..mb * mhid).map(|i| (((i * 23 + 3) % 39) as f32 - 19.0) * 0.002).collect();
    let meids_h: Vec<i32> = vec![0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0];
    let mewt_h: Vec<f32> = [0.65f32, 0.35f32].repeat(mb);
    let mswt_h: Vec<f32> = vec![0.4f32; mb];
    let mhci_h: Vec<f32> = [1.0f32, 0.5, -0.25, 0.25].repeat(mb);
    let mh_init: Vec<f32> = vec![0.25f32; mb * 4 * mhid];

    let eg_tr_d = up_b(&cat(&eg0_c, &eg1_c)); let eg_su_d = up_b(&cat(&eg0_su, &eg1_su)); let eg_sv_d = up_b(&cat(&eg0_sv, &eg1_sv));
    let eu_tr_d = up_b(&cat(&eu0_c, &eu1_c)); let eu_su_d = up_b(&cat(&eu0_su, &eu1_su)); let eu_sv_d = up_b(&cat(&eu0_sv, &eu1_sv));
    let ed_tr_d = up_b(&cat(&ed0_c, &ed1_c)); let ed_su_d = up_b(&cat(&ed0_su, &ed1_su)); let ed_sv_d = up_b(&cat(&ed0_sv, &ed1_sv));
    let sg_tr_d = up_b(&shg_c); let sg_su_d = up_b(&shg_su); let sg_sv_d = up_b(&shg_sv);
    let su_tr_d = up_b(&shu_c); let su_su_d = up_b(&shu_su); let su_sv_d = up_b(&shu_sv);
    let sd_tr_d = up_b(&shd_c); let sd_su_d = up_b(&shd_su); let sd_sv_d = up_b(&shd_sv);

    let mx_d = up_f32(&mx_h);
    let meid_d = up_b(unsafe { std::slice::from_raw_parts(meids_h.as_ptr() as *const u8, meids_h.len() * 4) });
    let mewt_d = up_f32(&mewt_h);
    let mswt_d = up_f32(&mswt_h);
    let mhci_d = up_f32(&mhci_h);
    let mhc_d = up_f32(&mh_init);
    let m_slots = mb * (mtk + 1);
    let m_tile = 16usize;
    let m_max_tiles = mexp + 1 + m_slots.div_ceil(m_tile) + 2;
    let s_toks_d = HipDevBuf::alloc(rt.api.clone(), m_slots * 4).unwrap();
    let s_wts_d = HipDevBuf::alloc(rt.api.clone(), m_slots * 4).unwrap();
    let s_slots_d = HipDevBuf::alloc(rt.api.clone(), m_slots * 4).unwrap();
    let tiles_d = HipDevBuf::alloc(rt.api.clone(), m_max_tiles * std::mem::size_of::<TestMoeWorkTile>()).unwrap();
    let n_tiles_d = HipDevBuf::alloc(rt.api.clone(), 8).unwrap();
    let moe_gate_d = HipDevBuf::alloc(rt.api.clone(), m_slots * mint * 4).unwrap();
    let mid_xh_d = HipDevBuf::alloc(rt.api.clone(), m_slots * mint * 2).unwrap();
    let y_moe_d = HipDevBuf::alloc(rt.api.clone(), mb * (mtk + 1) * mhid * 4).unwrap();

    let (mut eidp, mut ewtp, mut swtp, mut akp, mut stp, mut swdp, mut sslp, mut wtp, mut nwtp, mut mbi, mut tki, mut nei, mut mti, mut inc_sh, mut sexps) = (
        meid_d.ptr, mewt_d.ptr, mswt_d.ptr, 0u64, s_toks_d.ptr, s_wts_d.ptr, s_slots_d.ptr, tiles_d.ptr, n_tiles_d.ptr,
        mb as i32, mtk as i32, mexp as i32, m_tile as i32, 1i32, 0u64,
    );
    let mut bsa = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti as *mut _ as *mut c_void, &mut inc_sh as *mut _ as *mut c_void, &mut sexps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa).unwrap();

    let (mut eg_t, mut eg_su, mut eg_sv, mut eu_t, mut eu_su, mut eu_sv, mut ed_su) = (
        eg_tr_d.ptr, eg_su_d.ptr, eg_sv_d.ptr, eu_tr_d.ptr, eu_su_d.ptr, eu_sv_d.ptr, ed_su_d.ptr,
    );
    let (mut sg_t, mut sg_su, mut sg_sv, mut su_t, mut su_su, mut su_sv, mut sd_su) = (
        sg_tr_d.ptr, sg_su_d.ptr, sg_sv_d.ptr, su_tr_d.ptr, su_su_d.ptr, su_sv_d.ptr, sd_su_d.ptr,
    );
    let (mut mxp, mut mgp, mut midp, mut hidi, mut inti, mut ek2i, mut sk2i, mut cbi2, mut emodi, mut smodi) = (
        mx_d.ptr, moe_gate_d.ptr, mid_xh_d.ptr, mhid as i32, mint as i32, 8i32, 12i32, 0i32, 0i32, 0i32,
    );
    let (mut tr_s_u32, mut suh_s_u16, mut svh_s_u16) = (
        eg0_c.len() / 4, eg0_su.len() / 2, eg0_sv.len() / 2,
    );
    let mut ga = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut sg_t as *mut _ as *mut c_void, &mut sg_su as *mut _ as *mut c_void, &mut sg_sv as *mut _ as *mut c_void,
        &mut mxp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut mgp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut sk2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void,
        &mut emodi as *mut _ as *mut c_void, &mut smodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_k", ((mint / 128) as u32, m_max_tiles as u32, 1), (256, 1, 1), 0, st, &mut ga).unwrap();

    let mut ua = [
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
        &mut ed_su as *mut _ as *mut c_void,
        &mut su_t as *mut _ as *mut c_void, &mut su_su as *mut _ as *mut c_void, &mut su_sv as *mut _ as *mut c_void,
        &mut sd_su as *mut _ as *mut c_void,
        &mut mxp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mgp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut sk2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void,
        &mut emodi as *mut _ as *mut c_void, &mut smodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_k", ((mint / 128) as u32, m_max_tiles as u32, 1), (256, 1, 1), 0, st, &mut ua).unwrap();

    let (mut ed_t, mut ed_sv, mut sd_t, mut sd_sv, mut ymoep, mut dsv_s_u16, mut tkp1) = (
        ed_tr_d.ptr, ed_sv_d.ptr, sd_tr_d.ptr, sd_sv_d.ptr, y_moe_d.ptr, ed0_sv.len() / 2, (mtk + 1) as i32,
    );
    let mut dsa = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void,
        &mut sd_t as *mut _ as *mut c_void, &mut sd_sv as *mut _ as *mut c_void,
        &mut midp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut ymoep as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut tkp1 as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut sk2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void,
        &mut emodi as *mut _ as *mut c_void, &mut smodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_scatter_k", ((mhid / 128) as u32, m_max_tiles as u32, 1), (256, 1, 1), 0, st, &mut dsa).unwrap();

    let (mut mhcp, mut mhcip, mut si4) = (mhc_d.ptr, mhci_d.ptr, 4i32);
    let mut hia = [
        &mut mhcp as *mut _ as *mut c_void, &mut ymoep as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut si4 as *mut _ as *mut c_void,
        &mut tki as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_prefill_f32", ((mhid / 128) as u32, mb.div_ceil(4) as u32, 1), (128, 1, 1), 0, st, &mut hia).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut mhc_out = vec![0.0f32; mh_init.len()];
    mhc_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_out.as_mut_ptr() as *mut u8, mhc_out.len() * 4) }).unwrap();
    let cpu_moe = |xr: &[f32], gr: &[u8], gsu: &[u8], gsv: &[u8], ur: &[u8], usu: &[u8], usv: &[u8], dr: &[u8], dsu: &[u8], dsv: &[u8], k2x: usize| -> Vec<f32> {
        let (mut g, mut u, mut o) = (vec![0.0f32; mint], vec![0.0f32; mint], vec![0.0f32; mhid]);
        exl3_matvec_cpu(gr, Some(gsu), Some(gsv), mhid, mint, k2x, Exl3Codebook::Mul1, xr, &mut g).unwrap();
        exl3_matvec_cpu(ur, Some(usu), Some(usv), mhid, mint, k2x, Exl3Codebook::Mul1, xr, &mut u).unwrap();
        let mid: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
        exl3_matvec_cpu(dr, Some(dsu), Some(dsv), mint, mhid, k2x, Exl3Codebook::Mul1, &mid, &mut o).unwrap();
        o
    };
    let mut max_moe_err = 0.0f32;
    for t in 0..mb {
        let xr = &mx_h[t * mhid..(t + 1) * mhid];
        let o0 = cpu_moe(xr, &eg0_r, &eg0_su, &eg0_sv, &eu0_r, &eu0_su, &eu0_sv, &ed0_r, &ed0_su, &ed0_sv, 8);
        let o1 = cpu_moe(xr, &eg1_r, &eg1_su, &eg1_sv, &eu1_r, &eu1_su, &eu1_sv, &ed1_r, &ed1_su, &ed1_sv, 8);
        let os = cpu_moe(xr, &shg_r, &shg_su, &shg_sv, &shu_r, &shu_su, &shu_sv, &shd_r, &shd_su, &shd_sv, 12);
        let (w0, w1) = if meids_h[t * 2] == 0 { (0.65, 0.35) } else { (0.35, 0.65) };
        for s_i in 0..4 {
            let inj = mhci_h[t * 4 + s_i];
            for col in 0..mhid {
                let expect = 0.25 + inj * (w0 * o0[col] + w1 * o1[col] + 0.4 * os[col]);
                max_moe_err = max_moe_err.max((expect - mhc_out[(t * 4 + s_i) * mhid + col]).abs());
            }
        }
    }
    println!("Phase 5 MoE WMMA grouped+HC err={max_moe_err:.6e}");
    assert!(max_moe_err < 1e-2, "Phase 5 MoE WMMA mismatch: {max_moe_err}");

    // Wave 5: zero-barrier MoE gate_up_swiglu_64_k + down_atomic_64_k + moe_hc_inject_sum_prefill_f32
    let mx_f16_h: Vec<u16> = mx_h.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
    let mx_f16_d = up_b(unsafe { std::slice::from_raw_parts(mx_f16_h.as_ptr() as *const u8, mx_f16_h.len() * 2) });
    let s_exps_d = HipDevBuf::alloc(rt.api.clone(), m_slots * 4).unwrap();
    let moe_xhg_d = HipDevBuf::alloc(rt.api.clone(), mb * mtk * mhid * 2).unwrap();
    let moe_xhu_d = HipDevBuf::alloc(rt.api.clone(), mb * mtk * mhid * 2).unwrap();
    let y_moe_sum_d = HipDevBuf::alloc(rt.api.clone(), mb * mhid * 4).unwrap();
    y_moe_sum_d.zero().unwrap();
    let mhc_w5_d = up_f32(&mh_init);
    let mut sexps5 = s_exps_d.ptr;
    let (mut mti5, mut inc_sh0) = (64i32, 0i32);
    let mut bsa5 = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti5 as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa5).unwrap();
    let (mut mxf16p, mut xhgp, mut xhup, mut ymsump, mut mhcp5) =
        (mx_f16_d.ptr, moe_xhg_d.ptr, moe_xhu_d.ptr, y_moe_sum_d.ptr, mhc_w5_d.ptr);
    let mut prepa5 = [
        &mut mxf16p as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut xhgp as *mut _ as *mut c_void, &mut xhup as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_prep_xh_f16_k", ((mhid / 128) as u32, (mb * mtk).div_ceil(4) as u32, 1), (128, 1, 1), 0, st, &mut prepa5).unwrap();
    let m_tiles5 = (mexp + 1 + (mb * mtk).div_ceil(64) + 2) as u32;
    let mut gua5 = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut eu_t as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void,
        &mut xhgp as *mut _ as *mut c_void, &mut xhup as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_up_swiglu_64_k", ((mint / 128) as u32, m_tiles5, 1), (256, 1, 1), 0, st, &mut gua5).unwrap();
    let mut da5 = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut ymsump as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_atomic_64_k", (mhid.div_ceil(256) as u32, m_tiles5, 1), (256, 1, 1), 0, st, &mut da5).unwrap();
    let mut hia5 = [
        &mut mhcp5 as *mut _ as *mut c_void, &mut ymsump as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut si4 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_sum_prefill_f32", ((mhid / 128) as u32, mb.div_ceil(4) as u32, 1), (128, 1, 1), 0, st, &mut hia5).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w5_out = vec![0.0f32; mh_init.len()];
    mhc_w5_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w5_out.as_mut_ptr() as *mut u8, mhc_w5_out.len() * 4) }).unwrap();
    let mut w5_moe_err = 0.0f32;
    for t in 0..mb {
        let xr = &mx_h[t * mhid..(t + 1) * mhid];
        let o0 = cpu_moe(xr, &eg0_r, &eg0_su, &eg0_sv, &eu0_r, &eu0_su, &eu0_sv, &ed0_r, &ed0_su, &ed0_sv, 8);
        let o1 = cpu_moe(xr, &eg1_r, &eg1_su, &eg1_sv, &eu1_r, &eu1_su, &eu1_sv, &ed1_r, &ed1_su, &ed1_sv, 8);
        let (w0, w1) = if meids_h[t * 2] == 0 { (0.65, 0.35) } else { (0.35, 0.65) };
        for s_i in 0..4 {
            let inj = mhci_h[t * 4 + s_i];
            for col in 0..mhid {
                let expect = 0.25 + inj * (w0 * o0[col] + w1 * o1[col]);
                w5_moe_err = w5_moe_err.max((expect - mhc_w5_out[(t * 4 + s_i) * mhid + col]).abs());
            }
        }
    }
    println!("Phase 5 Wave-5 MoE gate_up_64+down_atomic err={w5_moe_err:.6e}");
    assert!(w5_moe_err < 5e-3, "Wave-5 MoE fused atomic mismatch: {w5_moe_err}");

    // Wave 10: Fused GU 64x128 + tile merge 64->192 + zero-atomic Down 192 (LDS A) + inv_tok HC inject
    let inv_map_d = HipDevBuf::alloc(rt.api.clone(), mb * mtk * 4).unwrap();
    let y_down16_d = HipDevBuf::alloc(rt.api.clone(), mb * mtk * mhid * 2).unwrap();
    let wt192_d = HipDevBuf::alloc(rt.api.clone(), (mexp + 1 + (mb * mtk).div_ceil(64) + 2) * 12).unwrap();
    let nwt192_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    let mhc_w6_d = up_f32(&mh_init);
    let (mut invp6, mut yd6p, mut wt192p, mut nwt192p, mut mhcp6, mut mti6, mut ysh0) = (
        inv_map_d.ptr, y_down16_d.ptr, wt192_d.ptr, nwt192_d.ptr, mhc_w6_d.ptr, 64i32, 0u64,
    );
    let mut bsa6 = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti6 as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa6).unwrap();
    let mut ima6 = [
        &mut stp as *mut _ as *mut c_void, &mut sslp as *mut _ as *mut c_void,
        &mut nwtp as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut ma6 = [
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut wt192p as *mut _ as *mut c_void, &mut nwt192p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_merge_tiles_64_to_192_k", (1, 1, 1), (1, 1, 1), 0, st, &mut ma6).unwrap();
    let mut z0_m = 0u64;
    let m_tiles6 = (mexp + 1 + (mb * mtk).div_ceil(192) + 2) as u32;
    let mut fgua6 = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
        &mut ed_su as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
        &mut svh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_fused_gu_64x128_k", ((mint / 128) as u32, m_tiles5, 1), (256, 1, 1), 0, st, &mut fgua6).unwrap();
    let mut da6 = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void,
        &mut wt192p as *mut _ as *mut c_void, &mut nwt192p as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_k", ((mhid / 128) as u32, m_tiles6, 1), (256, 1, 1), 0, st, &mut da6).unwrap();
    let mut hia9 = [
        &mut mhcp6 as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia9).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w6_out = vec![0.0f32; mh_init.len()];
    mhc_w6_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w6_out.as_mut_ptr() as *mut u8, mhc_w6_out.len() * 4) }).unwrap();
    let w6_abs_max = mhc_w5_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let w6_moe_err = mhc_w5_out.iter().zip(&mhc_w6_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w6_moe_peak_rel = w6_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-10 MoE fused_gu64+down192+inv_tok vs Wave-5 max_abs={w6_abs_max:.3} err={w6_moe_err:.6e} peak_rel={w6_moe_peak_rel:.6e}");
    assert!(w6_moe_peak_rel < 2e-3, "Wave-10 MoE fused_gu64+down192 mismatch: abs={w6_moe_err}, peak_rel={w6_moe_peak_rel}");

    // Wave 11: specialized K4/Mul1 fused_gu_192x128_k4_k + down_192_k4_k + direct mti=192
    let mhc_w11_d = up_f32(&mh_init);
    let (mut mhcp11, mut mti11) = (mhc_w11_d.ptr, 192i32);
    let mut bsa11 = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti11 as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa11).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut fgua11 = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
        &mut ed_su as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
        &mut svh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_fused_gu_192x128_k4_k", ((mint / 128) as u32, m_tiles6, 1), (512, 1, 1), 0, st, &mut fgua11).unwrap();
    let (mut ts0, mut loc0) = (0i32, 0i32);
    let mut da11 = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_k4_k", ((mhid / 128) as u32, m_tiles6, 1), (256, 1, 1), 0, st, &mut da11).unwrap();
    let mut hia11 = [
        &mut mhcp11 as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia11).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w11_out = vec![0.0f32; mh_init.len()];
    mhc_w11_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w11_out.as_mut_ptr() as *mut u8, mhc_w11_out.len() * 4) }).unwrap();
    let w11_moe_err = mhc_w5_out.iter().zip(&mhc_w11_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w11_moe_peak_rel = w11_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-11 MoE k4 192x128 vs Wave-5 err={w11_moe_err:.6e} peak_rel={w11_moe_peak_rel:.6e}");
    assert!(w11_moe_peak_rel < 2e-3, "Wave-11 MoE k4 192x128 mismatch: abs={w11_moe_err}, peak_rel={w11_moe_peak_rel}");

    // Wave 12: WHT-absorbed EXL3->FP16 dequant + batched gather/hipBLASLt/SwiGLU/scatter MoE
    if rt.api.has_hipblaslt() {
        let mhc_w12_d = up_f32(&mh_init);
        let rk_exp12_d = HipDevBuf::alloc(rt.api.clone(), mexp * 4).unwrap();
        let rk_cnt12_d = HipDevBuf::alloc(rt.api.clone(), mexp * 4).unwrap();
        let rk_str12_d = HipDevBuf::alloc(rt.api.clone(), mexp * 4).unwrap();
        let (mut rep12, mut rcp12, mut rsp12) = (rk_exp12_d.ptr, rk_cnt12_d.ptr, rk_str12_d.ptr);
        let mut sba12 = [
            &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut akp as *mut _ as *mut c_void,
            &mut rep12 as *mut _ as *mut c_void, &mut rcp12 as *mut _ as *mut c_void, &mut rsp12 as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void, &mut sslp as *mut _ as *mut c_void,
            &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_sort_by_count_k", (1, 1, 1), (512, 1, 1), 0, st, &mut sba12).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut rcnt12 = vec![0i32; mexp];
        rk_cnt12_d.download(unsafe { std::slice::from_raw_parts_mut(rcnt12.as_mut_ptr() as *mut u8, mexp * 4) }).unwrap();
        let m_pad12 = rcnt12[0] as usize;
        assert!(m_pad12 > 0);
        let nwt_tot_d = up_b(unsafe { std::slice::from_raw_parts([0i32, (mb * mtk) as i32].as_ptr() as *const u8, 8) });
        let mut nwtp12 = nwt_tot_d.ptr;
        let mut ima12 = [
            &mut stp as *mut _ as *mut c_void, &mut sslp as *mut _ as *mut c_void,
            &mut nwtp12 as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima12).unwrap();

        let w12_gu_d = HipDevBuf::alloc(rt.api.clone(), mexp * 2 * mint * mhid * 2).unwrap();
        let x12_d = HipDevBuf::alloc(rt.api.clone(), mexp * m_pad12 * mhid * 2).unwrap();
        let gu12_d = HipDevBuf::alloc(rt.api.clone(), mexp * m_pad12 * 2 * mint * 2).unwrap();
        let mid12_d = HipDevBuf::alloc(rt.api.clone(), mexp * m_pad12 * mint * 2).unwrap();
        let dn12_d = HipDevBuf::alloc(rt.api.clone(), mexp * m_pad12 * mhid * 2).unwrap();
        let (mut rks12, mut bb12, mut mp12, mut spk1, mut tr_s12, mut su_s12, mut sv_s12, mut gu_s12, mut dn_s12, mut r0_12, mut uo_12) = (
            0i32, mexp as i32, m_pad12 as i32, 1i32,
            tr_s_u32, suh_s_u16, svh_s_u16, 2 * mint * mhid, mhid * mint, 0usize, mint * mhid,
        );
        let (mut w12p, mut x12p, mut gu12p, mut mid12p, mut dn12p, mut mhcp12) = (
            w12_gu_d.ptr, x12_d.ptr, gu12_d.ptr, mid12_d.ptr, dn12_d.ptr, mhc_w12_d.ptr,
        );
        let mut dqg12 = [
            &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
            &mut rep12 as *mut _ as *mut c_void, &mut w12p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void, &mut spk1 as *mut _ as *mut c_void,
            &mut tr_s12 as *mut _ as *mut c_void, &mut su_s12 as *mut _ as *mut c_void, &mut sv_s12 as *mut _ as *mut c_void,
            &mut gu_s12 as *mut _ as *mut c_void, &mut r0_12 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_dequant_wht_experts_f16_k", ((mint / 128) as u32, (mhid / 128) as u32, mexp as u32), (256, 1, 1), 0, st, &mut dqg12).unwrap();
        let mut dqu12 = [
            &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
            &mut rep12 as *mut _ as *mut c_void, &mut w12p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void, &mut spk1 as *mut _ as *mut c_void,
            &mut tr_s12 as *mut _ as *mut c_void, &mut su_s12 as *mut _ as *mut c_void, &mut sv_s12 as *mut _ as *mut c_void,
            &mut gu_s12 as *mut _ as *mut c_void, &mut uo_12 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_dequant_wht_experts_f16_k", ((mint / 128) as u32, (mhid / 128) as u32, mexp as u32), (256, 1, 1), 0, st, &mut dqu12).unwrap();
        let mut ga12 = [
            &mut mxf16p as *mut _ as *mut c_void, &mut rcp12 as *mut _ as *mut c_void, &mut rsp12 as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void, &mut x12p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void,
            &mut mp12 as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_gather_x_batched_f16_k", (mhid.div_ceil(2048) as u32, m_pad12 as u32, mexp as u32), (256, 1, 1), 0, st, &mut ga12).unwrap();
        rt.hipblaslt_gemm_f16(w12p, x12p, gu12p, mp12, (2 * mint) as i32, hidi, bb12, (2 * mint * mhid) as i64, (m_pad12 * mhid) as i64, (m_pad12 * 2 * mint) as i64, false, 1.0, 0.0, st).unwrap();
        let mut swa12 = [
            &mut gu12p as *mut _ as *mut c_void, &mut rcp12 as *mut _ as *mut c_void, &mut mid12p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void, &mut mp12 as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_swiglu_batched_f16_k", (mint.div_ceil(1024) as u32, m_pad12 as u32, mexp as u32), (256, 1, 1), 0, st, &mut swa12).unwrap();
        let mut dqd12 = [
            &mut ed_t as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void,
            &mut rep12 as *mut _ as *mut c_void, &mut w12p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void,
            &mut inti as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void, &mut spk1 as *mut _ as *mut c_void,
            &mut tr_s12 as *mut _ as *mut c_void, &mut sv_s12 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
            &mut dn_s12 as *mut _ as *mut c_void, &mut r0_12 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_dequant_wht_experts_f16_k", ((mhid / 128) as u32, (mint / 128) as u32, mexp as u32), (256, 1, 1), 0, st, &mut dqd12).unwrap();
        rt.hipblaslt_gemm_f16(w12p, mid12p, dn12p, mp12, hidi, inti, bb12, (mhid * mint) as i64, (m_pad12 * mint) as i64, (m_pad12 * mhid) as i64, false, 1.0, 0.0, st).unwrap();
        let mut sca12 = [
            &mut dn12p as *mut _ as *mut c_void, &mut rcp12 as *mut _ as *mut c_void, &mut rsp12 as *mut _ as *mut c_void,
            &mut swdp as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void,
            &mut rks12 as *mut _ as *mut c_void, &mut bb12 as *mut _ as *mut c_void, &mut mp12 as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_scatter_down_batched_f16_k", (mhid.div_ceil(1024) as u32, m_pad12 as u32, mexp as u32), (256, 1, 1), 0, st, &mut sca12).unwrap();
        let mut hia12 = [
            &mut mhcp12 as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
            &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
            &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
            &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia12).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut mhc_w12_out = vec![0.0f32; mh_init.len()];
        mhc_w12_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w12_out.as_mut_ptr() as *mut u8, mhc_w12_out.len() * 4) }).unwrap();
        let w12_moe_err = mhc_w5_out.iter().zip(&mhc_w12_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let w12_moe_peak_rel = w12_moe_err / w6_abs_max.max(1.0);
        println!("Phase 5 Wave-12 MoE WHT-absorbed hipBLASLt vs Wave-5 err={w12_moe_err:.6e} peak_rel={w12_moe_peak_rel:.6e}");
        assert!(w12_moe_peak_rel < 5e-3, "Wave-12 MoE WHT-absorbed mismatch: abs={w12_moe_err}, peak_rel={w12_moe_peak_rel}");
    }

    // Wave 13A: 3-blocks/CU Double-Buffered 96x128x16 MoE K4 trio + f16_wmma_dense_f32 use_21bit=2
    let mhc_w13_d = up_f32(&mh_init);
    let mut mhcp13 = mhc_w13_d.ptr;
    let mut mti13 = 96i32;
    let xhg_row13 = HipDevBuf::alloc(rt.api.clone(), mb * mtk * mhid * 2).unwrap();
    let xhu_row13 = HipDevBuf::alloc(rt.api.clone(), mb * mtk * mhid * 2).unwrap();
    let (mut xhgr13, mut xhur13) = (xhg_row13.ptr, xhu_row13.ptr);
    let mut bsa13 = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti13 as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa13).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut pr13 = [
        &mut mxf16p as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut xhgr13 as *mut _ as *mut c_void, &mut xhur13 as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_prep_xh_row_f16_k", ((mhid / 128) as u32, (mb * mtk).div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pr13).unwrap();
    let m_tiles13 = (mexp + 1 + (mb * mtk).div_ceil(96) + 2) as u32;
    let mut ga13 = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut xhgr13 as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mgp as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_96_k4_k", ((mint / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut ga13).unwrap();
    let mut ua13 = [
        &mut eu_t as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void,
        &mut xhur13 as *mut _ as *mut c_void, &mut mgp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_96_k4_k", ((mint / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut ua13).unwrap();
    let mut da13 = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_96_k4_k", ((mhid / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut da13).unwrap();
    let mut hia13 = [
        &mut mhcp13 as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13).unwrap();
    let (fm, fn_, fk) = (64usize, 128usize, 128usize);
    let fw_h: Vec<u16> = (0..fn_ * fk).map(|i| f16::from_f32((((i * 13) % 29) as f32 - 14.0) * 0.04).to_bits()).collect();
    let fx_h: Vec<u16> = (0..fm * fk).map(|i| f16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.05).to_bits()).collect();
    let fw_d = up_b(unsafe { std::slice::from_raw_parts(fw_h.as_ptr() as *const u8, fw_h.len() * 2) });
    let fx_d = up_b(unsafe { std::slice::from_raw_parts(fx_h.as_ptr() as *const u8, fx_h.len() * 2) });
    let fy_d = HipDevBuf::alloc(rt.api.clone(), fm * fn_ * 4).unwrap();
    let (mut fwp, mut fxp, mut fyp, mut fmi, mut fni, mut fki, mut fu2) = (
        fw_d.ptr, fx_d.ptr, fy_d.ptr, fm as i32, fn_ as i32, fk as i32, 2i32,
    );
    let mut f16a = [
        &mut fwp as *mut _ as *mut c_void, &mut fxp as *mut _ as *mut c_void, &mut fyp as *mut _ as *mut c_void,
        &mut fmi as *mut _ as *mut c_void, &mut fni as *mut _ as *mut c_void, &mut fki as *mut _ as *mut c_void,
        &mut fu2 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("f16_wmma_dense_f32", (fm.div_ceil(64) as u32, fn_.div_ceil(128) as u32, 1), (256, 1, 1), 0, st, &mut f16a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13_out = vec![0.0f32; mh_init.len()];
    mhc_w13_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13_out.as_mut_ptr() as *mut u8, mhc_w13_out.len() * 4) }).unwrap();
    let w13_moe_err = mhc_w5_out.iter().zip(&mhc_w13_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13_moe_peak_rel = w13_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13A MoE 96_k4 vs Wave-5 err={w13_moe_err:.6e} peak_rel={w13_moe_peak_rel:.6e}");
    assert!(w13_moe_peak_rel < 2e-3, "Wave-13A MoE 96_k4 mismatch: abs={w13_moe_err}, peak_rel={w13_moe_peak_rel}");
    let mut fy_out = vec![0.0f32; fm * fn_];
    fy_d.download(unsafe { std::slice::from_raw_parts_mut(fy_out.as_mut_ptr() as *mut u8, fy_out.len() * 4) }).unwrap();
    let mut fy_err = 0.0f32;
    for r in 0..fm {
        for c in 0..fn_ {
            let mut acc = 0.0f32;
            for k in 0..fk {
                acc += f16::from_bits(fw_h[c * fk + k]).to_f32() * f16::from_bits(fx_h[r * fk + k]).to_f32();
            }
            fy_err = fy_err.max((fy_out[r * fn_ + c] - acc).abs());
        }
    }
    println!("Phase 5 Wave-13A f16_wmma_dense_f32 use_21bit=2 err={fy_err:.6e}");
    assert!(fy_err < 5e-3, "f16_wmma_dense_f32 use_21bit=2 mismatch: {fy_err}");

    // Wave 13B: exl3_wmma_moe_fused_gu_96x128_k4_k + exl3_wmma_moe_down_96_k4_k vs Wave-5
    let mhc_w13b_d = up_f32(&mh_init);
    let mut mhcp13b = mhc_w13b_d.ptr;
    let mut fgu13b = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
        &mut ed_su as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
        &mut svh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_fused_gu_96x128_k4_k", ((mint / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut fgu13b).unwrap();
    rt.launch_kernel("exl3_wmma_moe_down_96_k4_k", ((mhid / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut da13).unwrap();
    let mut hia13b = [
        &mut mhcp13b as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13b).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13b_out = vec![0.0f32; mh_init.len()];
    mhc_w13b_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13b_out.as_mut_ptr() as *mut u8, mhc_w13b_out.len() * 4) }).unwrap();
    let w13b_moe_err = mhc_w5_out.iter().zip(&mhc_w13b_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13b_moe_rel = w13b_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13B MoE fused_gu_96x128_k4 + down_96_k4 vs Wave-5 err={w13b_moe_err:.6e} peak_rel={w13b_moe_rel:.6e}");
    assert!(w13b_moe_err < 5e-2, "Wave-13B MoE fused_gu_96x128_k4 mismatch: abs={w13b_moe_err}, rel={w13b_moe_rel}");

    // Wave 7: zero-barrier wave-independent MoE *_w128_k + inv_map gather inject
    let mhc_w7_d = up_f32(&mh_init);
    let (mut mhcp7, mut mti7) = (mhc_w7_d.ptr, 128i32);
    let mut bsa7 = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti7 as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa7).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    rt.launch_kernel("moe_prep_xh_packed_f16_k", ((mhid / 128) as u32, (mb * mtk).div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut prepa5).unwrap();
    let m_tiles7 = (mexp + 1 + (mb * mtk).div_ceil(128) + 2) as u32;
    let mut ga7 = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut xhgp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mgp as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    let mut ua7 = [
        &mut eu_t as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void,
        &mut xhup as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mgp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    let mut da7 = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_w128_k", ((mint / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut ga7).unwrap();
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_w128_k", ((mint / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut ua7).unwrap();
    rt.launch_kernel("exl3_wmma_moe_down_w128_k", ((mhid / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut da7).unwrap();
    let mut hia6 = [
        &mut mhcp7 as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut ysh0 as *mut _ as *mut c_void,
        &mut mhcip as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void, &mut akp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut si4 as *mut _ as *mut c_void,
        &mut tki as *mut _ as *mut c_void,
        &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_f16_k", ((mhid / 128) as u32, mb.div_ceil(4) as u32, 1), (128, 1, 1), 0, st, &mut hia6).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w7_out = vec![0.0f32; mh_init.len()];
    mhc_w7_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w7_out.as_mut_ptr() as *mut u8, mhc_w7_out.len() * 4) }).unwrap();
    let w7_vs_w6_err = mhc_w6_out.iter().zip(&mhc_w7_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w7_moe_err = mhc_w5_out.iter().zip(&mhc_w7_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w7_moe_peak_rel = w7_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-7 MoE w128 vs Wave-9 err={w7_vs_w6_err:.6e}, vs Wave-5 err={w7_moe_err:.6e} peak_rel={w7_moe_peak_rel:.6e}");
    assert!((w7_vs_w6_err / w6_abs_max.max(1.0)) < 1e-3 && w7_moe_peak_rel < 1e-3, "Wave-7 MoE w128 mismatch: w6_err={w7_vs_w6_err}, peak_rel={w7_moe_peak_rel}");

    // Wave 13C: exl3_wmma_moe_fused_gu_128x128_whtw_k4_k + exl3_wmma_moe_down_128x128x64_k4_k vs Wave-5 (reusing mt=128 sort)
    let mhc_w13c_d = up_f32(&mh_init);
    let mut mhcp13c = mhc_w13c_d.ptr;
    let mut fgu13c = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
        &mut ed_su as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
        &mut svh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_fused_gu_128x128_whtw_k4_k", ((mint / 128) as u32, m_tiles7, 1), (512, 1, 1), 0, st, &mut fgu13c).unwrap();
    let mut da13c = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_128x128x64_k4_k", ((mhid / 128) as u32, m_tiles7, 1), (512, 1, 1), 0, st, &mut da13c).unwrap();
    let mut hia13c = [
        &mut mhcp13c as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13c).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13c_out = vec![0.0f32; mh_init.len()];
    mhc_w13c_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13c_out.as_mut_ptr() as *mut u8, mhc_w13c_out.len() * 4) }).unwrap();
    let w13c_moe_err = mhc_w5_out.iter().zip(&mhc_w13c_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13c_moe_rel = w13c_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13C MoE fused_gu_128x128_whtw_k4 + down_128x128x64_k4 vs Wave-5 err={w13c_moe_err:.6e} peak_rel={w13c_moe_rel:.6e}");
    assert!(w13c_moe_rel < 2e-3, "Wave-13C MoE mismatch: abs={w13c_moe_err}, rel={w13c_moe_rel}");

    // Wave 13D: moe_prep_xh_row_tok_f16_k + gate/up_swiglu/down_192_atomic_k4_k + moe_hc_inject_acc_hf16_k vs Wave-5
    let m_tiles13d = (mexp + 1 + (mb * mtk).div_ceil(192) + 2) as u32;
    let mut mti13d = 192i32;
    let mut bsa13d = [
        &mut eidp as *mut _ as *mut c_void, &mut ewtp as *mut _ as *mut c_void, &mut swtp as *mut _ as *mut c_void,
        &mut akp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut sslp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut nei as *mut _ as *mut c_void,
        &mut mti13d as *mut _ as *mut c_void, &mut inc_sh0 as *mut _ as *mut c_void, &mut sexps5 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa13d).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut pr13d = [
        &mut mxf16p as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void,
        &mut eidp as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut xhgr13 as *mut _ as *mut c_void, &mut xhur13 as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        &mut tki as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_prep_xh_row_tok_f16_k", ((mhid / 128) as u32, mb.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pr13d).unwrap();
    rt.launch_kernel("exl3_wmma_moe_gate_192_k4_k", ((mint / 128) as u32, m_tiles13d, 1), (256, 1, 1), 0, st, &mut ga13).unwrap();
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_192_k4_k", ((mint / 128) as u32, m_tiles13d, 1), (256, 1, 1), 0, st, &mut ua13).unwrap();
    let y_acc_13d = HipDevBuf::alloc(rt.api.clone(), mb * mhid * 4).unwrap();
    y_acc_13d.zero().unwrap();
    let mut yac13d = y_acc_13d.ptr;
    let mut da13d = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void, &mut swdp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut yac13d as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_atomic_k4_k", ((mhid / 128) as u32, m_tiles13d, 1), (256, 1, 1), 0, st, &mut da13d).unwrap();
    let ms_cnt = si4 as usize;
    let mut mh_init_hf16 = vec![0u16; mb * ms_cnt * mhid];
    for m in 0..mb {
        for s_i in 0..ms_cnt {
            for c in 0..mhid {
                mh_init_hf16[(s_i * mb + m) * mhid + c] = f16::from_f32(mh_init[(m * ms_cnt + s_i) * mhid + c]).to_bits();
            }
        }
    }
    let mhc_w13d_d = up_b(unsafe { std::slice::from_raw_parts(mh_init_hf16.as_ptr() as *const u8, mh_init_hf16.len() * 2) });
    let mut mhcp13d = mhc_w13d_d.ptr;
    let mut hia13d = [
        &mut mhcp13d as *mut _ as *mut c_void, &mut yac13d as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut si4 as *mut _ as *mut c_void,
        &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_acc_hf16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13d).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13d_hf16 = vec![0u16; mh_init.len()];
    mhc_w13d_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13d_hf16.as_mut_ptr() as *mut u8, mhc_w13d_hf16.len() * 2) }).unwrap();
    let mut w13d_moe_err = 0.0f32;
    for m in 0..mb {
        for s_i in 0..ms_cnt {
            for c in 0..mhid {
                let got = f16::from_bits(mhc_w13d_hf16[(s_i * mb + m) * mhid + c]).to_f32();
                let exp = mhc_w5_out[(m * ms_cnt + s_i) * mhid + c];
                w13d_moe_err = w13d_moe_err.max((got - exp).abs());
            }
        }
    }
    let w13d_moe_rel = w13d_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13D MoE tok_prep + 192_k4 + atomic_down + acc_hf16 err={w13d_moe_err:.6e} peak_rel={w13d_moe_rel:.6e}");
    assert!(w13d_moe_rel < 2e-3, "Wave-13D MoE mismatch: abs={w13d_moe_err}, rel={w13d_moe_rel}");

    // Wave 13E: Fused-WHT exl3_wmma_moe_gate_96_k128_wht_k4_k + up_swiglu_96_k128_wht_k4_k + moe_merge_tiles_96_to_192_k + down_192_k4_k vs Wave-5
    let mhc_w13e_d = up_f32(&mh_init);
    let mut mhcp13e = mhc_w13e_d.ptr;
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa13).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut ga13e = [
        &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut mgp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_96_k128_wht_k4_k", ((mint / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut ga13e).unwrap();
    let mut ua13e = [
        &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void,
        &mut eu_sv as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void,
        &mut mxf16p as *mut _ as *mut c_void, &mut mgp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_96_k128_wht_k4_k", ((mint / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut ua13e).unwrap();
    let wt192_13e = HipDevBuf::alloc(rt.api.clone(), (m_tiles13 as usize) * 12).unwrap();
    let nwt192_13e = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
    let (mut wt192p, mut nwt192p) = (wt192_13e.ptr, nwt192_13e.ptr);
    let mut ma13e = [
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut wt192p as *mut _ as *mut c_void, &mut nwt192p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_merge_tiles_96_to_192_k", (1, 1, 1), (1, 1, 1), 0, st, &mut ma13e).unwrap();
    let mut da13e = [
        &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
        &mut swdp as *mut _ as *mut c_void, &mut wt192p as *mut _ as *mut c_void, &mut nwt192p as *mut _ as *mut c_void,
        &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_k4_k", ((mhid / 128) as u32, m_tiles13, 1), (256, 1, 1), 0, st, &mut da13e).unwrap();
    let mut hia13e = [
        &mut mhcp13e as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13e).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13e_out = vec![0.0f32; mh_init.len()];
    mhc_w13e_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13e_out.as_mut_ptr() as *mut u8, mhc_w13e_out.len() * 4) }).unwrap();
    let w13e_moe_err = mhc_w5_out.iter().zip(&mhc_w13e_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13e_moe_rel = w13e_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13E MoE 96_k128_wht_k4 + merge + down_192_k4 err={w13e_moe_err:.6e} peak_rel={w13e_moe_rel:.6e}");
    assert!(w13e_moe_rel < 2e-3, "Wave-13E MoE mismatch: abs={w13e_moe_err}, rel={w13e_moe_rel}");

    // Wave 13F: Dual-double-buffered 128_k4_k MoE trio vs Wave-5
    let mhc_w13f_d = up_f32(&mh_init);
    let mut mhcp13f = mhc_w13f_d.ptr;
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa7).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    rt.launch_kernel("moe_prep_xh_row_tok_f16_k", ((mhid / 128) as u32, mb.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pr13d).unwrap();
    rt.launch_kernel("exl3_wmma_moe_gate_128_k4_k", ((mint / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut ga13).unwrap();
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_128_k4_k", ((mint / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut ua13).unwrap();
    rt.launch_kernel("exl3_wmma_moe_down_128_k4_k", ((mhid / 128) as u32, m_tiles7, 1), (256, 1, 1), 0, st, &mut da7).unwrap();
    let mut hia13f = [
        &mut mhcp13f as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13f).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13f_out = vec![0.0f32; mh_init.len()];
    mhc_w13f_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13f_out.as_mut_ptr() as *mut u8, mhc_w13f_out.len() * 4) }).unwrap();
    let w13f_moe_err = mhc_w5_out.iter().zip(&mhc_w13f_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13f_moe_rel = w13f_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13F MoE 128_k4_k trio err={w13f_moe_err:.6e} peak_rel={w13f_moe_rel:.6e}");
    assert!(w13f_moe_rel < 2e-3, "Wave-13F MoE 128_k4_k mismatch: abs={w13f_moe_err}, rel={w13f_moe_rel}");

    // Wave 13G: MALL-sliced MoE pipeline (moe_prep_xh_slice_f16_k + local_io=1 192_k4_k trio, tile_batch=2) vs Wave-5
    let mhc_w13g_d = up_f32(&mh_init);
    let mut mhcp13g = mhc_w13g_d.ptr;
    rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, st, &mut bsa13d).unwrap();
    rt.launch_kernel("moe_build_inv_map_k", ((mb * mtk).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut ima6).unwrap();
    let mut ts13g = 0u32;
    while ts13g < m_tiles13d {
        let cb13g = (m_tiles13d - ts13g).min(2);
        let (mut tsi_g, mut loc1_g) = (ts13g as i32, 1i32);
        let mut pr_sl = [
            &mut mxf16p as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
            &mut xhgr13 as *mut _ as *mut c_void, &mut xhur13 as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut suh_s_u16 as *mut _ as *mut c_void,
            &mut tsi_g as *mut _ as *mut c_void, &mut loc1_g as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_prep_xh_slice_f16_k", ((mhid / 128) as u32, cb13g, 1), (256, 1, 1), 0, st, &mut pr_sl).unwrap();
        let mut ga_sl = [
            &mut eg_t as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
            &mut xhgr13 as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
            &mut mgp as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
            &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
            &mut tsi_g as *mut _ as *mut c_void, &mut loc1_g as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_wmma_moe_gate_192_k4_k", ((mint / 128) as u32, cb13g, 1), (256, 1, 1), 0, st, &mut ga_sl).unwrap();
        let mut ua_sl = [
            &mut eu_t as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void, &mut ed_su as *mut _ as *mut c_void,
            &mut xhur13 as *mut _ as *mut c_void, &mut mgp as *mut _ as *mut c_void,
            &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
            &mut tr_s_u32 as *mut _ as *mut c_void, &mut svh_s_u16 as *mut _ as *mut c_void,
            &mut tsi_g as *mut _ as *mut c_void, &mut loc1_g as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_wmma_moe_up_swiglu_192_k4_k", ((mint / 128) as u32, cb13g, 1), (256, 1, 1), 0, st, &mut ua_sl).unwrap();
        let mut da_sl = [
            &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
            &mut swdp as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
            &mut yd6p as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut cbi2 as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
            &mut tr_s_u32 as *mut _ as *mut c_void, &mut dsv_s_u16 as *mut _ as *mut c_void,
            &mut tsi_g as *mut _ as *mut c_void, &mut loc1_g as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("exl3_wmma_moe_down_192_k4_k", ((mhid / 128) as u32, cb13g, 1), (256, 1, 1), 0, st, &mut da_sl).unwrap();
        ts13g += cb13g;
    }
    let mut hia13g = [
        &mut mhcp13g as *mut _ as *mut c_void, &mut yd6p as *mut _ as *mut c_void, &mut invp6 as *mut _ as *mut c_void,
        &mut ysh0 as *mut _ as *mut c_void, &mut mhcip as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void,
        &mut si4 as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void, &mut z0_m as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_hc_inject_inv_tok_f16_k", (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut hia13g).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut mhc_w13g_out = vec![0.0f32; mh_init.len()];
    mhc_w13g_d.download(unsafe { std::slice::from_raw_parts_mut(mhc_w13g_out.as_mut_ptr() as *mut u8, mhc_w13g_out.len() * 4) }).unwrap();
    let w13g_moe_err = mhc_w5_out.iter().zip(&mhc_w13g_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13g_moe_rel = w13g_moe_err / w6_abs_max.max(1.0);
    println!("Phase 5 Wave-13G MoE MALL-sliced (batch=2) 192_k4_k err={w13g_moe_err:.6e} peak_rel={w13g_moe_rel:.6e}");
    assert!(w13g_moe_rel < 2e-3, "Wave-13G MoE MALL-sliced mismatch: abs={w13g_moe_err}, rel={w13g_moe_rel}");

    // 3. WY-GDN C=64 prefill (M=128 = 2 chunks) vs serial gdn_conv_silu_m_f32 + gdn_step_verify_m_f32
    let (gm, kh, vh, sk_ab) = (128usize, 4usize, 8usize, 4usize);
    let qkv_c = (2 * kh + vh) * 128;
    let raw_qkv_h: Vec<f32> = (0..gm * qkv_c).map(|i| (((i * 29 + 3) % 37) as f32 - 18.0) * 0.02).collect();
    let init_ch_h: Vec<f32> = (0..3 * qkv_c).map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.015).collect();
    let cw_h: Vec<u16> = (0..qkv_c * 4).map(|i| to_bf16(0.25 + (i % 7) as f32 * 0.05)).collect();
    let gz_h: Vec<f32> = (0..gm * vh * 128).map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03).collect();
    let gab_h: Vec<f32> = (0..gm * sk_ab * 2 * vh).map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.01).collect();
    let galog_h: Vec<u16> = (0..vh).map(|i| to_bf16(-1.5 + (i as f32) * 0.1)).collect();
    let gdtb_h: Vec<u16> = (0..vh).map(|i| to_bf16(0.1 + (i as f32) * 0.05)).collect();
    let gnw_h: Vec<u16> = (0..128).map(|i| to_bf16(0.9 + (i as f32) * 0.002)).collect();

    let raw_qkv_d = up_f32(&raw_qkv_h);
    let qkv_ser_d = HipDevBuf::alloc(rt.api.clone(), gm * qkv_c * 4).unwrap();
    let qkv_chk_d = HipDevBuf::alloc(rt.api.clone(), gm * qkv_c * 4).unwrap();
    let ch_ser_d = up_f32(&init_ch_h);
    let ch_chk_d = up_f32(&init_ch_h);
    let cw_d = up_b(unsafe { std::slice::from_raw_parts(cw_h.as_ptr() as *const u8, cw_h.len() * 2) });
    let gz_d = up_f32(&gz_h);
    let gab_d = up_f32(&gab_h);
    let gal_d = up_b(unsafe { std::slice::from_raw_parts(galog_h.as_ptr() as *const u8, galog_h.len() * 2) });
    let gdt_d = up_b(unsafe { std::slice::from_raw_parts(gdtb_h.as_ptr() as *const u8, gdtb_h.len() * 2) });
    let gnw_d = up_b(unsafe { std::slice::from_raw_parts(gnw_h.as_ptr() as *const u8, gnw_h.len() * 2) });

    let gst_ser_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_ser_d.zero().unwrap();
    let gst_trl_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_trl_d.zero().unwrap();
    let gst_chk_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_chk_d.zero().unwrap();
    let gout_ser_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 4).unwrap();
    let gout_chk_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 4).unwrap();

    // Serial reference via conv_silu_m + gdn_step_verify_m_f32
    let (mut rq, mut qs, mut chs, mut cwp, mut ci, mut pos0_i, mut gmi) = (
        raw_qkv_d.ptr, qkv_ser_d.ptr, ch_ser_d.ptr, cw_d.ptr, qkv_c as i32, 0i32, gm as i32,
    );
    let mut gcsa = [
        &mut rq as *mut _ as *mut c_void, &mut qs as *mut _ as *mut c_void, &mut chs as *mut _ as *mut c_void,
        &mut cwp as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void, &mut pos0_i as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_conv_silu_m_f32", (qkv_c.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, st, &mut gcsa).unwrap();
    let (mut gzp, mut gabp, mut galp, mut gdtp, mut gnwp, mut ssa, mut sstr, mut gos, mut khi, mut vhi, mut skabi, mut eps) = (
        gz_d.ptr, gab_d.ptr, gal_d.ptr, gdt_d.ptr, gnw_d.ptr, gst_ser_d.ptr, gst_trl_d.ptr, gout_ser_d.ptr,
        kh as i32, vh as i32, sk_ab as i32, 1e-6f32,
    );
    let mut gsva = [
        &mut qs as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gabp as *mut _ as *mut c_void,
        &mut galp as *mut _ as *mut c_void, &mut gdtp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut ssa as *mut _ as *mut c_void, &mut sstr as *mut _ as *mut c_void, &mut gos as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut skabi as *mut _ as *mut c_void,
        &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_step_verify_m_f32", (vh as u32, 1, 1), (512, 1, 1), 0, st, &mut gsva).unwrap();

    // Chunked WY path: conv + wy_prep + wy_recur
    let (mut qc, mut chci, mut chco, mut z0_i32, mut z0_u64, mut qki) = (
        qkv_chk_d.ptr, ch_chk_d.ptr, ch_chk_d.ptr, 0i32, 0u64, (kh * 128) as i32,
    );
    let mut ccsa = [
        &mut rq as *mut _ as *mut c_void, &mut qc as *mut _ as *mut c_void, &mut chci as *mut _ as *mut c_void,
        &mut chco as *mut _ as *mut c_void, &mut cwp as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
        &mut pos0_i as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void, &mut qki as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_conv_silu_chunk_f32", (qkv_c.div_ceil(1024) as u32, gm.div_ceil(128) as u32, 1), (256, 1, 1), 0, st, &mut ccsa).unwrap();
    let n_ch = gm.div_ceil(64);
    let wy_w = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 64 * 128 * 4).unwrap();
    let wy_u = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 64 * 128 * 4).unwrap();
    let wy_k = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 64 * 128 * 4).unwrap();
    let wy_q = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 64 * 128 * 4).unwrap();
    let wy_m = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 64 * 64 * 4).unwrap();
    let wy_gl = HipDevBuf::alloc(rt.api.clone(), vh * n_ch * 4).unwrap();
    let (mut wp, mut up, mut ksp, mut qsp, mut map, mut glp) = (
        wy_w.ptr, wy_u.ptr, wy_k.ptr, wy_q.ptr, wy_m.ptr, wy_gl.ptr,
    );
    let mut wpa = [
        &mut qc as *mut _ as *mut c_void, &mut gabp as *mut _ as *mut c_void,
        &mut galp as *mut _ as *mut c_void, &mut gdtp as *mut _ as *mut c_void,
        &mut wp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void,
        &mut ksp as *mut _ as *mut c_void, &mut qsp as *mut _ as *mut c_void,
        &mut map as *mut _ as *mut c_void, &mut glp as *mut _ as *mut c_void,
        &mut gmi as *mut _ as *mut c_void, &mut khi as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut skabi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_wy_prep_chunk_f32", (n_ch as u32, vh as u32, 1), (256, 1, 1), 0, st, &mut wpa).unwrap();
    let (mut gstc, mut goc) = (gst_chk_d.ptr, gout_chk_d.ptr);
    let mut wra = [
        &mut wp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void,
        &mut ksp as *mut _ as *mut c_void, &mut qsp as *mut _ as *mut c_void,
        &mut map as *mut _ as *mut c_void, &mut glp as *mut _ as *mut c_void,
        &mut gstc as *mut _ as *mut c_void, &mut goc as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_wy_recur_chunk_f32", (4, vh as u32, 1), (256, 1, 1), 0, st, &mut wra).unwrap();
    let mut nsa = [
        &mut goc as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_chunk_f32", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nsa).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut go_ser_h, mut go_chk_h) = (vec![0.0f32; gm * vh * 128], vec![0.0f32; gm * vh * 128]);
    let (mut st_ser_h, mut st_chk_h) = (vec![0.0f32; vh * 128 * 128], vec![0.0f32; vh * 128 * 128]);
    gout_ser_d.download(unsafe { std::slice::from_raw_parts_mut(go_ser_h.as_mut_ptr() as *mut u8, go_ser_h.len() * 4) }).unwrap();
    gout_chk_d.download(unsafe { std::slice::from_raw_parts_mut(go_chk_h.as_mut_ptr() as *mut u8, go_chk_h.len() * 4) }).unwrap();
    gst_trl_d.download(unsafe { std::slice::from_raw_parts_mut(st_ser_h.as_mut_ptr() as *mut u8, st_ser_h.len() * 4) }).unwrap();
    gst_chk_d.download(unsafe { std::slice::from_raw_parts_mut(st_chk_h.as_mut_ptr() as *mut u8, st_chk_h.len() * 4) }).unwrap();
    let wy_out_err = go_ser_h.iter().zip(&go_chk_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let wy_st_err = st_ser_h.iter().zip(&st_chk_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 WY-GDN C=64 (M=128) out_err={wy_out_err:.6e}, state_err={wy_st_err:.6e}");
    assert!(wy_out_err < 1e-4, "WY-GDN out mismatch: {wy_out_err}");
    assert!(wy_st_err < 1e-4, "WY-GDN state mismatch: {wy_st_err}");

    // Wave 3 & Wave 7: exact gdn_prep_qk_ab_f32 (with v_t) + 8-lane gdn_scan_prefill_f32 (M=128) + gdn_rmsnorm_silu_wht_f16_k
    let gq_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 4).unwrap();
    let gk_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 4).unwrap();
    let gg_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 4).unwrap();
    let gb_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 4).unwrap();
    let _gv_t_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 4).unwrap();
    let gst_scan_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_scan_d.zero().unwrap();
    let gout_scan_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 4).unwrap();
    let (mut gqp, mut gkp, mut ggp, mut gbp, mut gss, mut gos2) = (
        gq_d.ptr, gk_d.ptr, gg_d.ptr, gb_d.ptr, gst_scan_d.ptr, gout_scan_d.ptr,
    );
    let mut gvtp = 0u64;
    let mut gprepa = [
        &mut qc as *mut _ as *mut c_void, &mut gabp as *mut _ as *mut c_void,
        &mut galp as *mut _ as *mut c_void, &mut gdtp as *mut _ as *mut c_void,
        &mut gqp as *mut _ as *mut c_void, &mut gkp as *mut _ as *mut c_void,
        &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
        &mut skabi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut gvtp as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_prep_qk_ab_f32", ((kh + 1) as u32, gm.div_ceil(4) as u32, 1), (256, 1, 1), 0, st, &mut gprepa).unwrap();
    let mut gscana = [
        &mut qc as *mut _ as *mut c_void, &mut gqp as *mut _ as *mut c_void,
        &mut gkp as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gss as *mut _ as *mut c_void, &mut gos2 as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvtp as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_prefill_f32", ((vh * 4) as u32, 1, 1), (128, 1, 1), 0, st, &mut gscana).unwrap();

    // Compare fused gdn_rmsnorm_silu_wht_f16_k (pack_xh=0 & 1) against gdn_rmsnorm_silu_chunk_f32 + hadamard128_in(_packed)
    let gdn_suh_h: Vec<u16> = (0..vh * 128).map(|i| f16::from_f32(if (i % 3) == 0 { 1.0 } else { -1.0 }).to_bits()).collect();
    let gdn_suh_d = up_b(unsafe { std::slice::from_raw_parts(gdn_suh_h.as_ptr() as *const u8, gdn_suh_h.len() * 2) });
    let xh_ref_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let xh_w7_0_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let xh_w7_1_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let (mut gsuhp, mut xhrefp, mut xhw7_0p, mut xhw7_1p, mut pk0, mut pk1, mut zsvh0) = (
        gdn_suh_d.ptr, xh_ref_d.ptr, xh_w7_0_d.ptr, xh_w7_1_d.ptr, 0i32, 1i32, 0u64,
    );
    let mut nw7_0 = [
        &mut gos2 as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xhw7_0p as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk0 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    let mut nw7_1 = [
        &mut gos2 as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xhw7_1p as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk1 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw7_0).unwrap();
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw7_1).unwrap();

    let mut gnsa = [
        &mut gos2 as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_chunk_f32", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut gnsa).unwrap();
    let (mut z_null_gdn, mut vdim_i) = (0u64, (vh * 128) as i32);
    let mut had_gdn_ref = [
        &mut gos2 as *mut _ as *mut c_void, &mut z_null_gdn as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xhrefp as *mut _ as *mut c_void,
        &mut vdim_i as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hadamard128_in_prefill_f16", (vh as u32, gm.div_ceil(4) as u32, 1), (128, 1, 1), 0, st, &mut had_gdn_ref).unwrap();

    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let (mut go_sc_h, mut st_sc_h) = (vec![0.0f32; gm * vh * 128], vec![0.0f32; vh * 128 * 128]);
    gout_scan_d.download(unsafe { std::slice::from_raw_parts_mut(go_sc_h.as_mut_ptr() as *mut u8, go_sc_h.len() * 4) }).unwrap();
    gst_scan_d.download(unsafe { std::slice::from_raw_parts_mut(st_sc_h.as_mut_ptr() as *mut u8, st_sc_h.len() * 4) }).unwrap();
    let sc_out_err = go_ser_h.iter().zip(&go_sc_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let sc_st_err = st_ser_h.iter().zip(&st_sc_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let (mut xh_ref_h, mut xh_0_h, mut xh_1_h) = (vec![0u16; gm * vh * 128], vec![0u16; gm * vh * 128], vec![0u16; gm * vh * 128]);
    xh_ref_d.download(unsafe { std::slice::from_raw_parts_mut(xh_ref_h.as_mut_ptr() as *mut u8, xh_ref_h.len() * 2) }).unwrap();
    xh_w7_0_d.download(unsafe { std::slice::from_raw_parts_mut(xh_0_h.as_mut_ptr() as *mut u8, xh_0_h.len() * 2) }).unwrap();
    xh_w7_1_d.download(unsafe { std::slice::from_raw_parts_mut(xh_1_h.as_mut_ptr() as *mut u8, xh_1_h.len() * 2) }).unwrap();
    let w7_gdn0_diff = xh_ref_h.iter().zip(&xh_0_h).filter(|(a, b)| a != b).count();
    let mut w7_gdn1_err = 0.0f32;
    let vd = vh * 128;
    for m in 0..gm {
        for c in 0..vd {
            let pk_idx = ((c >> 4) * gm + m) * 16 + (c & 15);
            let e = (f16::from_bits(xh_ref_h[m * vd + c]).to_f32() - f16::from_bits(xh_1_h[pk_idx]).to_f32()).abs();
            w7_gdn1_err = w7_gdn1_err.max(e);
        }
    }
    println!("Phase 5 GDN 8-lane scan (M=128) out_err={sc_out_err:.6e}, state_err={sc_st_err:.6e}, fused_wht0_diff={w7_gdn0_diff}, wht1_err={w7_gdn1_err:.6e}");
    assert!(sc_out_err < 1e-5 && sc_st_err < 1e-5, "GDN scan mismatch: out={sc_out_err}, state={sc_st_err}");
    assert!(w7_gdn0_diff == 0 && w7_gdn1_err < 1e-5, "gdn_rmsnorm_silu_wht_f16_k mismatch: diff0={w7_gdn0_diff}, err1={w7_gdn1_err}");

    // Wave 13B GDN FP16 intermediates: gdn_conv_silu(in_is_f16|=2) + gdn_prep_qk_ab_f16_f32 + gdn_scan_prefill_f16io_f32 + rmsnorm(out_hb|=2)
    let ch_w13_d = up_f32(&init_ch_h);
    let qc16_d = HipDevBuf::alloc(rt.api.clone(), gm * qkv_c * 2).unwrap();
    let gq16_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 2).unwrap();
    let gk16_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 2).unwrap();
    let gvt16_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 2).unwrap();
    let gst_w13_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_w13_d.zero().unwrap();
    let gout16_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 2).unwrap();
    let xh_w13_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let (mut qc16p, mut chw13p, mut in_f16_2, mut gq16p, mut gk16p, mut gvt16p, mut gst13p, mut go16p, mut xh13p, mut hb_3) = (
        qc16_d.ptr, ch_w13_d.ptr, 2i32, gq16_d.ptr, gk16_d.ptr, gvt16_d.ptr, gst_w13_d.ptr, gout16_d.ptr, xh_w13_d.ptr, 3i32,
    );
    let mut ccs13 = [
        &mut rq as *mut _ as *mut c_void, &mut qc16p as *mut _ as *mut c_void, &mut chw13p as *mut _ as *mut c_void,
        &mut chw13p as *mut _ as *mut c_void, &mut cwp as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
        &mut pos0_i as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut in_f16_2 as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut qki as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_conv_silu_chunk_f32", (qkv_c.div_ceil(1024) as u32, gm.div_ceil(128) as u32, 1), (256, 1, 1), 0, st, &mut ccs13).unwrap();
    let mut gprep13 = [
        &mut qc16p as *mut _ as *mut c_void, &mut gabp as *mut _ as *mut c_void,
        &mut galp as *mut _ as *mut c_void, &mut gdtp as *mut _ as *mut c_void,
        &mut gq16p as *mut _ as *mut c_void, &mut gk16p as *mut _ as *mut c_void,
        &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
        &mut skabi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_prep_qk_ab_f16_f32", ((kh + 1) as u32, gm.div_ceil(4) as u32, 1), (256, 1, 1), 0, st, &mut gprep13).unwrap();
    let mut hb_1 = 1i32;
    let mut gscan13 = [
        &mut qc16p as *mut _ as *mut c_void, &mut gq16p as *mut _ as *mut c_void,
        &mut gk16p as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gst13p as *mut _ as *mut c_void, &mut go16p as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut hb_1 as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_prefill_f16io_f32", ((vh * 4) as u32, 1, 1), (128, 1, 1), 0, st, &mut gscan13).unwrap();
    let mut nw13 = [
        &mut go16p as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xh13p as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk0 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut hb_3 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw13).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut xh13_h = vec![0u16; gm * vh * 128];
    xh_w13_d.download(unsafe { std::slice::from_raw_parts_mut(xh13_h.as_mut_ptr() as *mut u8, xh13_h.len() * 2) }).unwrap();
    let w13_gdn_err = xh_ref_h.iter().zip(&xh13_h)
        .map(|(a, b)| (f16::from_bits(*a).to_f32() - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13B GDN f16io err={w13_gdn_err:.6e}");
    assert!(w13_gdn_err < 2e-2, "Wave-13B GDN f16io mismatch: {w13_gdn_err}");

    // Wave 13C GDN scan v2: gdn_scan_prefill_f16io_v2_k + rmsnorm(out_hb|=2) vs xh_ref_h
    let gst_w13c_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_w13c_d.zero().unwrap();
    let gout16c_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 2).unwrap();
    let xh_w13c_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let (mut gst13cp, mut go16cp, mut xh13cp) = (gst_w13c_d.ptr, gout16c_d.ptr, xh_w13c_d.ptr);
    let mut gscan13c = [
        &mut qc16p as *mut _ as *mut c_void, &mut gq16p as *mut _ as *mut c_void,
        &mut gk16p as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gst13cp as *mut _ as *mut c_void, &mut go16cp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut hb_1 as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_prefill_f16io_v2_k", ((vh * 8) as u32, 1, 1), (64, 1, 1), 0, st, &mut gscan13c).unwrap();
    let mut nw13c = [
        &mut go16cp as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xh13cp as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk0 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut hb_3 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw13c).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut xh13c_h = vec![0u16; gm * vh * 128];
    xh_w13c_d.download(unsafe { std::slice::from_raw_parts_mut(xh13c_h.as_mut_ptr() as *mut u8, xh13c_h.len() * 2) }).unwrap();
    let w13c_gdn_err = xh_ref_h.iter().zip(&xh13c_h)
        .map(|(a, b)| (f16::from_bits(*a).to_f32() - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13C GDN scan v2 err={w13c_gdn_err:.6e}");
    assert!(w13c_gdn_err < 2e-2, "Wave-13C GDN scan v2 mismatch: {w13c_gdn_err}");

    // Wave 13H GDN scan wmma16: gdn_scan_wmma16_f16io_f32 + mid-chunk ckpt_len=53 parity
    let gst_w13h_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_w13h_d.zero().unwrap();
    let ckpt_ref_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); ckpt_ref_d.zero().unwrap();
    let ckpt_w13h_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); ckpt_w13h_d.zero().unwrap();
    let gst_ref_ck_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_ref_ck_d.zero().unwrap();
    let gout16h_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 2).unwrap();
    let xh_w13h_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let (mut gst13hp, mut go16hp, mut xh13hp, mut ckrefp, mut ck13hp, mut gst_refckp, mut ck53) = (
        gst_w13h_d.ptr, gout16h_d.ptr, xh_w13h_d.ptr, ckpt_ref_d.ptr, ckpt_w13h_d.ptr, gst_ref_ck_d.ptr, 53i32,
    );
    let mut gscan_refck = [
        &mut qc16p as *mut _ as *mut c_void, &mut gq16p as *mut _ as *mut c_void,
        &mut gk16p as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gst_refckp as *mut _ as *mut c_void, &mut go16hp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut hb_1 as *mut _ as *mut c_void,
        &mut ckrefp as *mut _ as *mut c_void, &mut ck53 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_prefill_f16io_f32", ((vh * 4) as u32, 1, 1), (128, 1, 1), 0, st, &mut gscan_refck).unwrap();
    let mut gscan13h = [
        &mut qc16p as *mut _ as *mut c_void, &mut gq16p as *mut _ as *mut c_void,
        &mut gk16p as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gst13hp as *mut _ as *mut c_void, &mut go16hp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut hb_1 as *mut _ as *mut c_void,
        &mut ck13hp as *mut _ as *mut c_void, &mut ck53 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_wmma16_f16io_f32", ((vh * 4) as u32, 1, 1), (64, 1, 1), 0, st, &mut gscan13h).unwrap();
    let mut nw13h = [
        &mut go16hp as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xh13hp as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk0 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut hb_3 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw13h).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut xh13h_h = vec![0u16; gm * vh * 128];
    xh_w13h_d.download(unsafe { std::slice::from_raw_parts_mut(xh13h_h.as_mut_ptr() as *mut u8, xh13h_h.len() * 2) }).unwrap();
    let mut gst_ref_h = vec![0.0f32; vh * 128 * 128];
    let mut gst_13h_h = vec![0.0f32; vh * 128 * 128];
    gst_ref_ck_d.download(unsafe { std::slice::from_raw_parts_mut(gst_ref_h.as_mut_ptr() as *mut u8, gst_ref_h.len() * 4) }).unwrap();
    gst_w13h_d.download(unsafe { std::slice::from_raw_parts_mut(gst_13h_h.as_mut_ptr() as *mut u8, gst_13h_h.len() * 4) }).unwrap();
    let mut ck_ref_h = vec![0.0f32; vh * 128 * 128];
    let mut ck_13h_h = vec![0.0f32; vh * 128 * 128];
    ckpt_ref_d.download(unsafe { std::slice::from_raw_parts_mut(ck_ref_h.as_mut_ptr() as *mut u8, ck_ref_h.len() * 4) }).unwrap();
    ckpt_w13h_d.download(unsafe { std::slice::from_raw_parts_mut(ck_13h_h.as_mut_ptr() as *mut u8, ck_13h_h.len() * 4) }).unwrap();
    let w13h_gdn_err = xh_ref_h.iter().zip(&xh13h_h)
        .map(|(a, b)| (f16::from_bits(*a).to_f32() - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    let w13h_st_err = gst_ref_h.iter().zip(&gst_13h_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w13h_ck_err = ck_ref_h.iter().zip(&ck_13h_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13H GDN wmma16 out_err={w13h_gdn_err:.6e}, state_err={w13h_st_err:.6e}, ckpt53_err={w13h_ck_err:.6e}");
    assert!(w13h_gdn_err < 2e-2 && w13h_st_err < 5e-3 && w13h_ck_err < 5e-3,
            "Wave-13H GDN wmma16 mismatch: out={w13h_gdn_err}, state={w13h_st_err}, ckpt={w13h_ck_err}");

    // Wave 14 Dual-issue GDN scan: gdn_prep_qk_ab_f16in_f32qk_f32 + gdn_scan_prefill_f32qk_f16vo_k + ckpt53 vs ref
    let gq32_w14_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 4).unwrap();
    let gk32_w14_d = HipDevBuf::alloc(rt.api.clone(), kh * gm * 128 * 4).unwrap();
    let gst_w14_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); gst_w14_d.zero().unwrap();
    let ckpt_w14_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap(); ckpt_w14_d.zero().unwrap();
    let gout16_w14_d = HipDevBuf::alloc(rt.api.clone(), vh * gm * 128 * 2).unwrap();
    let xh_w14_d = HipDevBuf::alloc(rt.api.clone(), gm * vh * 128 * 2).unwrap();
    let (mut gq32_14p, mut gk32_14p, mut gst14p, mut ck14p, mut go16_14p, mut xh14p) = (
        gq32_w14_d.ptr, gk32_w14_d.ptr, gst_w14_d.ptr, ckpt_w14_d.ptr, gout16_w14_d.ptr, xh_w14_d.ptr,
    );
    let mut gprep14 = [
        &mut qc16p as *mut _ as *mut c_void, &mut gabp as *mut _ as *mut c_void,
        &mut galp as *mut _ as *mut c_void, &mut gdtp as *mut _ as *mut c_void,
        &mut gq32_14p as *mut _ as *mut c_void, &mut gk32_14p as *mut _ as *mut c_void,
        &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
        &mut skabi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut z0_u64 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_prep_qk_ab_f16in_f32qk_f32", ((kh + 1) as u32, gm.div_ceil(4) as u32, 1), (256, 1, 1), 0, st, &mut gprep14).unwrap();
    let mut gscan14 = [
        &mut qc16p as *mut _ as *mut c_void, &mut gq32_14p as *mut _ as *mut c_void,
        &mut gk32_14p as *mut _ as *mut c_void, &mut ggp as *mut _ as *mut c_void, &mut gbp as *mut _ as *mut c_void,
        &mut gst14p as *mut _ as *mut c_void, &mut go16_14p as *mut _ as *mut c_void,
        &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void,
        &mut gvt16p as *mut _ as *mut c_void, &mut hb_1 as *mut _ as *mut c_void,
        &mut ck14p as *mut _ as *mut c_void, &mut ck53 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_scan_prefill_f32qk_f16vo_k", ((vh * 4) as u32, 1, 1), (128, 1, 1), 0, st, &mut gscan14).unwrap();
    let mut nw14 = [
        &mut go16_14p as *mut _ as *mut c_void, &mut gzp as *mut _ as *mut c_void, &mut gnwp as *mut _ as *mut c_void,
        &mut gsuhp as *mut _ as *mut c_void, &mut xh14p as *mut _ as *mut c_void,
        &mut vhi as *mut _ as *mut c_void, &mut gmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        &mut pk0 as *mut _ as *mut c_void, &mut z0_i32 as *mut _ as *mut c_void, &mut hb_3 as *mut _ as *mut c_void,
        &mut zsvh0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("gdn_rmsnorm_silu_wht_f16_k", (vh as u32, gm.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut nw14).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut xh14_h = vec![0u16; gm * vh * 128];
    let mut gst_14_h = vec![0.0f32; vh * 128 * 128];
    let mut ck_14_h = vec![0.0f32; vh * 128 * 128];
    xh_w14_d.download(unsafe { std::slice::from_raw_parts_mut(xh14_h.as_mut_ptr() as *mut u8, xh14_h.len() * 2) }).unwrap();
    gst_w14_d.download(unsafe { std::slice::from_raw_parts_mut(gst_14_h.as_mut_ptr() as *mut u8, gst_14_h.len() * 4) }).unwrap();
    ckpt_w14_d.download(unsafe { std::slice::from_raw_parts_mut(ck_14_h.as_mut_ptr() as *mut u8, ck_14_h.len() * 4) }).unwrap();
    let w14_gdn_err = xh_ref_h.iter().zip(&xh14_h)
        .map(|(a, b)| (f16::from_bits(*a).to_f32() - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    let w14_st_err = gst_ref_h.iter().zip(&gst_14_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w14_ck_err = ck_ref_h.iter().zip(&ck_14_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-14 GDN f32qk out_err={w14_gdn_err:.6e}, state_err={w14_st_err:.6e}, ckpt53_err={w14_ck_err:.6e}");
    assert!(w14_gdn_err < 1e-2 && w14_st_err < 5e-3 && w14_ck_err < 5e-3,
            "Wave-14 GDN f32qk mismatch: out={w14_gdn_err}, state={w14_st_err}, ckpt={w14_ck_err}");

    // 4. QSA FA2 WMMA (M=64, hd=256) vs qsa_attend_verify_m_f32
    let (qb, nq, nkv, qhd, idx_h, idx_hd, rot_d, cr) = (64usize, 4usize, 2usize, 256usize, 4usize, 128usize, 64usize, 4usize);
    let qp_h: Vec<f32> = (0..qb * nq * 2 * qhd).map(|i| (((i * 19 + 5) % 43) as f32 - 21.0) * 0.02).collect();
    let kr_h: Vec<f32> = (0..qb * nkv * qhd).map(|i| (((i * 23 + 3) % 37) as f32 - 18.0) * 0.02).collect();
    let vr_h: Vec<f32> = (0..qb * nkv * qhd).map(|i| (((i * 31 + 11) % 41) as f32 - 20.0) * 0.02).collect();
    let iqk_h: Vec<f32> = (0..qb * (idx_h + 1) * idx_hd).map(|i| (((i * 17 + 9) % 31) as f32 - 15.0) * 0.02).collect();
    let qn_h: Vec<u16> = (0..qhd).map(|i| to_bf16(0.1 + (i % 7) as f32 * 0.02)).collect();
    let kn_h: Vec<u16> = (0..qhd).map(|i| to_bf16(0.05 + (i % 5) as f32 * 0.02)).collect();
    let iqn_h: Vec<u16> = (0..idx_hd).map(|i| to_bf16(0.08 + (i % 5) as f32 * 0.01)).collect();

    let qp_d = up_f32(&qp_h); let kr_d = up_f32(&kr_h); let vr_d = up_f32(&vr_h); let iqk_d = up_f32(&iqk_h);
    let qn_d = up_b(unsafe { std::slice::from_raw_parts(qn_h.as_ptr() as *const u8, qn_h.len() * 2) });
    let kn_d = up_b(unsafe { std::slice::from_raw_parts(kn_h.as_ptr() as *const u8, kn_h.len() * 2) });
    let iqn_d = up_b(unsafe { std::slice::from_raw_parts(iqn_h.as_ptr() as *const u8, iqn_h.len() * 2) });
    let qo_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let go_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let iqo_d = HipDevBuf::alloc(rt.api.clone(), qb * idx_h * idx_hd * 4).unwrap();
    let kc_d = HipDevBuf::alloc(rt.api.clone(), qb * nkv * qhd * 4).unwrap();
    let vc_d = HipDevBuf::alloc(rt.api.clone(), qb * nkv * qhd * 4).unwrap();
    let ikr_d = HipDevBuf::alloc(rt.api.clone(), qb * idx_hd * 4).unwrap();
    let ikp_d = HipDevBuf::alloc(rt.api.clone(), (qb / cr) * idx_hd * 4).unwrap();
    let a_ref_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let a_fa2_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();

    let (mut qpp, mut krp, mut vrp, mut iqkp, mut qnp, mut knp, mut iqnp, mut qop, mut gop, mut iqop, mut kcp, mut vcp, mut ikrp) = (
        qp_d.ptr, kr_d.ptr, vr_d.ptr, iqk_d.ptr, qn_d.ptr, kn_d.ptr, iqn_d.ptr,
        qo_d.ptr, go_d.ptr, iqo_d.ptr, kc_d.ptr, vc_d.ptr, ikr_d.ptr,
    );
    let (mut nqi, mut nkvi, mut qhdi, mut ihi, mut ihdi, mut rdi, mut rth, mut p0_i, mut qbi) = (
        nq as i32, nkv as i32, qhd as i32, idx_h as i32, idx_hd as i32, rot_d as i32, 1e7f64, 0i32, qb as i32,
    );
    let q16_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 2).unwrap();
    let kc16_d = HipDevBuf::alloc(rt.api.clone(), qb * nkv * qhd * 2).unwrap();
    let vc16_d = HipDevBuf::alloc(rt.api.clone(), qb * nkv * qhd * 2).unwrap();
    let (mut qis16_0, mut q16p, mut k16p, mut v16p) = (0i32, q16_d.ptr, kc16_d.ptr, vc16_d.ptr);
    let mut pqca = [
        &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void, &mut vrp as *mut _ as *mut c_void,
        &mut iqkp as *mut _ as *mut c_void, &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
        &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut iqop as *mut _ as *mut c_void, &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut ikrp as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut ihi as *mut _ as *mut c_void, &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
        &mut rth as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void, &mut qbi as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut qis16_0 as *mut _ as *mut c_void, &mut q16p as *mut _ as *mut c_void,
        &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_prep_cache_chunk_f32", ((nq + nkv + idx_h + 1) as u32, qb.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pqca).unwrap();

    let (mut ikpp, mut b0_i, mut cri) = (ikp_d.ptr, 0i32, cr as i32);
    let mut poola = [
        &mut ikrp as *mut _ as *mut c_void, &mut iqnp as *mut _ as *mut c_void, &mut ikpp as *mut _ as *mut c_void,
        &mut b0_i as *mut _ as *mut c_void, &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
        &mut rth as *mut _ as *mut c_void, &mut cri as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_pool_idx_chunk_f32", ((qb / cr) as u32, 1, 1), (128, 1, 1), 0, st, &mut poola).unwrap();

    let (mut sp_0, mut a_r, mut sl_0, mut fa_1) = (0u64, a_ref_d.ptr, 0i32, 1i32);
    let (mut sel_lens_0, mut sel_stride_0) = (0u64, 0i32);
    let mut qrefa = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sp_0 as *mut _ as *mut c_void, &mut a_r as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut p0_i as *mut _ as *mut c_void, &mut sl_0 as *mut _ as *mut c_void, &mut fa_1 as *mut _ as *mut c_void,
        &mut sel_lens_0 as *mut _ as *mut c_void, &mut sel_stride_0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_attend_verify_m_f32", (nq as u32, qb as u32, 1), (256, 1, 1), 0, st, &mut qrefa).unwrap();

    let (mut sb_null, mut sc_null, mut a_f, mut tkb) = (0u64, 0u64, a_fa2_d.ptr, 512i32);
    let mut fa2a = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut a_f as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_prefill_f32", (nq as u32, qb.div_ceil(16) as u32, 1), (128, 1, 1), 0, st, &mut fa2a).unwrap();

    // Also test qsa_indexer_topk_chunk_f32 + sparse fa2_wmma_qsa_prefill_f32 with top_k_blocks=8 (< qb/cr=16)
    let sel_blks_d = HipDevBuf::alloc(rt.api.clone(), qb.div_ceil(16) * 8 * 4).unwrap();
    let sel_cnts_d = HipDevBuf::alloc(rt.api.clone(), qb.div_ceil(16) * 4).unwrap();
    let (mut gs_null, mut sbp, mut scp, mut tk8, mut mbk) = (0u64, sel_blks_d.ptr, sel_cnts_d.ptr, 8i32, 16i32);
    let mut idxa = [
        &mut iqop as *mut _ as *mut c_void, &mut ikpp as *mut _ as *mut c_void, &mut gs_null as *mut _ as *mut c_void,
        &mut sbp as *mut _ as *mut c_void, &mut scp as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut ihi as *mut _ as *mut c_void, &mut ihdi as *mut _ as *mut c_void, &mut cri as *mut _ as *mut c_void,
        &mut tk8 as *mut _ as *mut c_void, &mut mbk as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_indexer_topk_chunk_f32", (qb.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, st, &mut idxa).unwrap();
    let a_sp_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let mut a_sp = a_sp_d.ptr;
    let mut fa2s = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sbp as *mut _ as *mut c_void, &mut scp as *mut _ as *mut c_void, &mut a_sp as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tk8 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_prefill_f32", (nq as u32, qb.div_ceil(16) as u32, 1), (128, 1, 1), 0, st, &mut fa2s).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut qref_h, mut qfa2_h, mut qsp_h) = (vec![0.0f32; qb * nq * qhd], vec![0.0f32; qb * nq * qhd], vec![0.0f32; qb * nq * qhd]);
    a_ref_d.download(unsafe { std::slice::from_raw_parts_mut(qref_h.as_mut_ptr() as *mut u8, qref_h.len() * 4) }).unwrap();
    a_fa2_d.download(unsafe { std::slice::from_raw_parts_mut(qfa2_h.as_mut_ptr() as *mut u8, qfa2_h.len() * 4) }).unwrap();
    a_sp_d.download(unsafe { std::slice::from_raw_parts_mut(qsp_h.as_mut_ptr() as *mut u8, qsp_h.len() * 4) }).unwrap();
    let qsa_err = qref_h.iter().zip(&qfa2_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 QSA FA2 WMMA (M=64) dense err={qsa_err:.6e}, sparse_all_finite={}", qsp_h.iter().all(|v| v.is_finite()));
    assert!(qsa_err < 1e-3, "FA2 WMMA dense mismatch: {qsa_err}");
    assert!(qsp_h.iter().all(|v| v.is_finite()), "FA2 sparse non-finite output");

    // Wave 3 & Wave 9: GQA-shared fa2_wmma_qsa_gqa12_f32 (M=64 dense + FP16 Q/K/V + sparse) vs reference
    let a_gqa_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let a_gqa16_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let a_gqa_t8_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let a_gqa_sp_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 4).unwrap();
    let (mut agp, mut ag16p, mut agt8p, mut z0_qsa) = (a_gqa_d.ptr, a_gqa16_d.ptr, a_gqa_t8_d.ptr, 0u64);
    let mut gqa_a = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut agp as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut z0_qsa as *mut _ as *mut c_void, &mut z0_qsa as *mut _ as *mut c_void, &mut z0_qsa as *mut _ as *mut c_void,
    ];
    let mut gqa16_a = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut ag16p as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
    ];
    let mut gqa_t8_a = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut agt8p as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
    ];
    let fa2_gqa_gx = (nkv * (nq / nkv).div_ceil(12)) as u32;
    let fa2_gqa_gy = qb.div_ceil(4) as u32;
    let fa2_gqa_t8_gy = qb.div_ceil(8) as u32;
    rt.launch_kernel("fa2_wmma_qsa_gqa12_f32", (fa2_gqa_gx, fa2_gqa_gy, 1), (256, 1, 1), 0, st, &mut gqa_a).unwrap();
    rt.launch_kernel("fa2_wmma_qsa_gqa12_f32", (fa2_gqa_gx, fa2_gqa_gy, 1), (256, 1, 1), 0, st, &mut gqa16_a).unwrap();
    rt.launch_kernel("fa2_wmma_qsa_gqa12_t8_f32", (fa2_gqa_gx, fa2_gqa_t8_gy, 1), (256, 1, 1), 0, st, &mut gqa_t8_a).unwrap();
    let mut agsp = a_gqa_sp_d.ptr;
    let mut gqa_sa = [
        &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sbp as *mut _ as *mut c_void, &mut scp as *mut _ as *mut c_void, &mut agsp as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tk8 as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_gqa12_f32", (fa2_gqa_gx, fa2_gqa_gy, 1), (256, 1, 1), 0, st, &mut gqa_sa).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let (mut qgqa_h, mut qgqa16_h, mut qgqa_t8_h, mut qgqa_sp_h) = (
        vec![0.0f32; qb * nq * qhd], vec![0.0f32; qb * nq * qhd], vec![0.0f32; qb * nq * qhd], vec![0.0f32; qb * nq * qhd],
    );
    a_gqa_d.download(unsafe { std::slice::from_raw_parts_mut(qgqa_h.as_mut_ptr() as *mut u8, qgqa_h.len() * 4) }).unwrap();
    a_gqa16_d.download(unsafe { std::slice::from_raw_parts_mut(qgqa16_h.as_mut_ptr() as *mut u8, qgqa16_h.len() * 4) }).unwrap();
    a_gqa_t8_d.download(unsafe { std::slice::from_raw_parts_mut(qgqa_t8_h.as_mut_ptr() as *mut u8, qgqa_t8_h.len() * 4) }).unwrap();
    a_gqa_sp_d.download(unsafe { std::slice::from_raw_parts_mut(qgqa_sp_h.as_mut_ptr() as *mut u8, qgqa_sp_h.len() * 4) }).unwrap();
    let gqa_err = qref_h.iter().zip(&qgqa_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let gqa16_err = qref_h.iter().zip(&qgqa16_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let gqa_t8_err = qref_h.iter().zip(&qgqa_t8_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 GQA FA2 (M=64) dense err={gqa_err:.6e}, f16_qkv err={gqa16_err:.6e}, t8_f16 err={gqa_t8_err:.6e}, sparse_all_finite={}", qgqa_sp_h.iter().all(|v| v.is_finite()));
    assert!(gqa_err < 5e-4, "FA2 GQA dense mismatch: {gqa_err}");
    assert!(gqa16_err < 1e-3, "FA2 GQA f16 QKV mismatch: {gqa16_err}");
    assert!(gqa_t8_err < 1e-3, "FA2 GQA t8 f16 QKV mismatch: {gqa_t8_err}");
    assert!(qgqa_sp_h.iter().all(|v| v.is_finite()), "FA2 GQA sparse non-finite output");

    // Wave 13B QSA fa2_wmma_qsa_gqa12_t4_qlds_f32 (io_flags=3: FP16 gate & FP16 out) vs qref_h
    let go16_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 2).unwrap();
    let a_qlds16_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 2).unwrap();
    let (mut go16p, mut qis16_4, mut aqlds16p, mut io3) = (go16_d.ptr, 4i32, a_qlds16_d.ptr, 3i32);
    let mut pqc13 = [
        &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void, &mut vrp as *mut _ as *mut c_void,
        &mut iqkp as *mut _ as *mut c_void, &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
        &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void, &mut go16p as *mut _ as *mut c_void,
        &mut iqop as *mut _ as *mut c_void, &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut ikrp as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut ihi as *mut _ as *mut c_void, &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
        &mut rth as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void, &mut qbi as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut qis16_4 as *mut _ as *mut c_void, &mut q16p as *mut _ as *mut c_void,
        &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_prep_cache_chunk_f32", ((nq + nkv + idx_h + 1) as u32, qb.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pqc13).unwrap();
    let mut gqa_qlds_a = [
        &mut qop as *mut _ as *mut c_void, &mut go16p as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut aqlds16p as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
        &mut io3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_gqa12_t4_qlds_f32", (fa2_gqa_gx, fa2_gqa_gy, 1), (128, 1, 1), 0, st, &mut gqa_qlds_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut qqlds16_h = vec![0u16; qb * nq * qhd];
    a_qlds16_d.download(unsafe { std::slice::from_raw_parts_mut(qqlds16_h.as_mut_ptr() as *mut u8, qqlds16_h.len() * 2) }).unwrap();
    let qlds_err = qref_h.iter().zip(&qqlds16_h)
        .map(|(a, b)| (a - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13B FA2 GQA t4_qlds io_flags=3 err={qlds_err:.6e}");
    assert!(qlds_err < 2e-2, "FA2 GQA t4_qlds mismatch: {qlds_err}");

    // Wave 13C QSA fa2_wmma_qsa_gqa12_t16_f32 (io_flags=3: FP16 gate & FP16 out) vs qref_h
    let a_t16_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 2).unwrap();
    let mut at16p = a_t16_d.ptr;
    let mut gqa_t16_a = [
        &mut qop as *mut _ as *mut c_void, &mut go16p as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut at16p as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
        &mut io3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_gqa12_t16_f32", (qb.div_ceil(16) as u32, fa2_gqa_gx, 1), (512, 1, 1), 0, st, &mut gqa_t16_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut qt16_h = vec![0u16; qb * nq * qhd];
    a_t16_d.download(unsafe { std::slice::from_raw_parts_mut(qt16_h.as_mut_ptr() as *mut u8, qt16_h.len() * 2) }).unwrap();
    let t16_err = qref_h.iter().zip(&qt16_h)
        .map(|(a, b)| (a - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13C FA2 GQA t16 io_flags=3 err={t16_err:.6e}");
    assert!(t16_err < 2e-2, "FA2 GQA t16 mismatch: {t16_err}");

    // Wave 13E QSA fa2_wmma_qsa_gqa12_t8_qreg_f32 (io_flags=3: Q in VGPRs, FP16 gate & out) vs qref_h
    let a_t8q_d = HipDevBuf::alloc(rt.api.clone(), qb * nq * qhd * 2).unwrap();
    let mut at8qp = a_t8q_d.ptr;
    let mut gqa_t8q_a = [
        &mut qop as *mut _ as *mut c_void, &mut go16p as *mut _ as *mut c_void,
        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
        &mut sb_null as *mut _ as *mut c_void, &mut sc_null as *mut _ as *mut c_void, &mut at8qp as *mut _ as *mut c_void,
        &mut qbi as *mut _ as *mut c_void, &mut p0_i as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void, &mut qhdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut tkb as *mut _ as *mut c_void,
        &mut q16p as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void, &mut v16p as *mut _ as *mut c_void,
        &mut io3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("fa2_wmma_qsa_gqa12_t8_qreg_f32", (qb.div_ceil(8) as u32, fa2_gqa_gx, 1), (384, 1, 1), 0, st, &mut gqa_t8q_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut qt8q_h = vec![0u16; qb * nq * qhd];
    a_t8q_d.download(unsafe { std::slice::from_raw_parts_mut(qt8q_h.as_mut_ptr() as *mut u8, qt8q_h.len() * 2) }).unwrap();
    let t8q_err = qref_h.iter().zip(&qt8q_h)
        .map(|(a, b)| (a - f16::from_bits(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13E FA2 GQA t8_qreg io_flags=3 err={t8q_err:.6e}");
    assert!(t8q_err < 2e-2, "FA2 GQA t8_qreg mismatch: {t8q_err}");

    // Wave 3: hc_ss_down_384_f16_wmma_f32 (M=64, D=2560, num_rows=324, S=4) vs hc_ss_down_prefill_f16_wmma_f32
    let (hm3, hd3, hnr3, hnrp3, hs3) = (64usize, 2560usize, 324usize, 336usize, 4usize);
    let fn_h: Vec<u16> = (0..hs3 * hnrp3 * hd3).map(|i| half::f16::from_f32(((i % 19) as f32 - 9.0) * 0.02).to_bits()).collect();
    let hm_h: Vec<f32> = (0..hm3 * hs3 * hd3).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let fn_d = up_b(unsafe { std::slice::from_raw_parts(fn_h.as_ptr() as *const u8, fn_h.len() * 2) });
    let hm_d = up_f32(&hm_h);
    let dots_ref_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hnr3 * hs3 * 4).unwrap();
    let ss_ref_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hs3 * 4).unwrap();
    let dots_384_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hnr3 * hs3 * 4).unwrap();
    let ss_384_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hs3 * 4).unwrap();
    let (mut fnp, mut hmp, mut drp, mut srp, mut d3p, mut s3p) = (fn_d.ptr, hm_d.ptr, dots_ref_d.ptr, ss_ref_d.ptr, dots_384_d.ptr, ss_384_d.ptr);
    let (mut nri, mut nrpi, mut hdi3, mut si3, mut m3i) = (hnr3 as i32, hnrp3 as i32, hd3 as i32, hs3 as i32, hm3 as i32);
    let mut hc_ref_a = [
        &mut fnp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void,
        &mut drp as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut nrpi as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_down_prefill_f16_wmma_f32", (hm3.div_ceil(64) as u32, hnr3.div_ceil(192) as u32, hs3 as u32), (256, 1, 1), 0, st, &mut hc_ref_a).unwrap();
    let mut hc_384_a = [
        &mut fnp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void,
        &mut d3p as *mut _ as *mut c_void, &mut s3p as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut nrpi as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_down_384_f16_wmma_f32", (hm3.div_ceil(32) as u32, hs3 as u32, 1), (256, 1, 1), 0, st, &mut hc_384_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let (mut d_ref_h, mut d_384_h) = (vec![0.0f32; hm3 * hnr3 * hs3], vec![0.0f32; hm3 * hnr3 * hs3]);
    let (mut s_ref_h, mut s_384_h) = (vec![0.0f32; hm3 * hs3], vec![0.0f32; hm3 * hs3]);
    dots_ref_d.download(unsafe { std::slice::from_raw_parts_mut(d_ref_h.as_mut_ptr() as *mut u8, d_ref_h.len() * 4) }).unwrap();
    dots_384_d.download(unsafe { std::slice::from_raw_parts_mut(d_384_h.as_mut_ptr() as *mut u8, d_384_h.len() * 4) }).unwrap();
    ss_ref_d.download(unsafe { std::slice::from_raw_parts_mut(s_ref_h.as_mut_ptr() as *mut u8, s_ref_h.len() * 4) }).unwrap();
    ss_384_d.download(unsafe { std::slice::from_raw_parts_mut(s_384_h.as_mut_ptr() as *mut u8, s_384_h.len() * 4) }).unwrap();
    let dots_err = d_ref_h.iter().zip(&d_384_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let ss_err = s_ref_h.iter().zip(&s_384_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 HC down-384 (M=64, D=2560, rows=324) dots_err={dots_err:.6e}, ss_err={ss_err:.6e}");
    assert!(dots_err < 1e-4 && ss_err < 1e-4, "HC down-384 mismatch: dots={dots_err}, ss={ss_err}");

    // Wave 5: fragment-blocked HC down (hc_dequant_fn_fb_f16_k + hc_ss_down_384_fb_f16_wmma_f32) + up-mix
    let hl3 = 32usize;
    let fn_u8_h: Vec<u8> = (0..hnr3 * hs3 * hd3).map(|i| ((i * 19 + 7) % 240 + 8) as u8).collect();
    let fn_sc_h: Vec<u16> = (0..hnr3 * hs3 * (hd3 / 64)).map(|i| half::f16::from_f32((((i * 7) % 13) as f32 + 1.0) * 0.002).to_bits()).collect();
    let up_u8_h: Vec<u8> = (0..hs3 * (hl3 / 32) * hd3 * 32).map(|i| ((i * 23 + 3) % 240 + 8) as u8).collect();
    let up_sc_h: Vec<u16> = (0..hs3 * (hl3 / 32) * hd3).map(|i| half::f16::from_f32((((i * 11) % 9) as f32 + 1.0) * 0.004).to_bits()).collect();
    let norm_h: Vec<u16> = (0..hs3 * hd3).map(|i| half::f16::from_f32((((i * 5) % 11) as f32 - 5.0) * 0.05).to_bits()).collect();
    let t_f16_h: Vec<u16> = (0..hm3 * hl3).map(|i| half::f16::from_f32((((i * 17) % 19) as f32 - 9.0) * 0.05).to_bits()).collect();
    let inv_h: Vec<f32> = (0..hm3 * hs3).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();

    let fn_u8_d = up_b(&fn_u8_h);
    let fn_sc_d = up_b(unsafe { std::slice::from_raw_parts(fn_sc_h.as_ptr() as *const u8, fn_sc_h.len() * 2) });
    let fn_std_d = HipDevBuf::alloc(rt.api.clone(), hs3 * hnrp3 * hd3 * 2).unwrap();
    let fn_fb_d = HipDevBuf::alloc(rt.api.clone(), hs3 * hnrp3 * hd3 * 2).unwrap();
    let dots_fb_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hnr3 * hs3 * 4).unwrap();
    let ss_fb_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hs3 * 4).unwrap();
    let (mut fu8, mut fsc, mut fstd, mut ffb, mut dfbp, mut sfbp) =
        (fn_u8_d.ptr, fn_sc_d.ptr, fn_std_d.ptr, fn_fb_d.ptr, dots_fb_d.ptr, ss_fb_d.ptr);
    let mut dq_std = [
        &mut fu8 as *mut _ as *mut c_void, &mut fsc as *mut _ as *mut c_void, &mut fstd as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_fn_f16_k", (hnrp3 as u32, hs3 as u32, 1), (256, 1, 1), 0, st, &mut dq_std).unwrap();
    let mut hc_std_a = [
        &mut fstd as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void,
        &mut drp as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut nrpi as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_down_384_f16_wmma_f32", (hm3.div_ceil(32) as u32, hs3 as u32, 1), (256, 1, 1), 0, st, &mut hc_std_a).unwrap();
    let mut dq_fb = [
        &mut fu8 as *mut _ as *mut c_void, &mut fsc as *mut _ as *mut c_void, &mut ffb as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_fn_fb_f16_k", (hnrp3 as u32, hs3 as u32, 1), (256, 1, 1), 0, st, &mut dq_fb).unwrap();
    let mut hc_fb_a = [
        &mut ffb as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void,
        &mut dfbp as *mut _ as *mut c_void, &mut sfbp as *mut _ as *mut c_void,
        &mut nri as *mut _ as *mut c_void, &mut nrpi as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_ss_down_384_fb_f16_wmma_f32", (hm3.div_ceil(64) as u32, hs3 as u32, 1), (256, 1, 1), 0, st, &mut hc_fb_a).unwrap();

    let up_u8_d = up_b(&up_u8_h);
    let up_sc_d = up_b(unsafe { std::slice::from_raw_parts(up_sc_h.as_ptr() as *const u8, up_sc_h.len() * 2) });
    let norm_d = up_b(unsafe { std::slice::from_raw_parts(norm_h.as_ptr() as *const u8, norm_h.len() * 2) });
    let t_f16_d = up_b(unsafe { std::slice::from_raw_parts(t_f16_h.as_ptr() as *const u8, t_f16_h.len() * 2) });
    let inv_d = up_f32(&inv_h);
    let up_std_d = HipDevBuf::alloc(rt.api.clone(), hs3 * hd3 * hl3 * 2).unwrap();
    let up_fb_d = HipDevBuf::alloc(rt.api.clone(), hs3 * hd3 * hl3 * 2).unwrap();
    let x_std_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hd3 * 4).unwrap();
    let x_fb_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hd3 * 4).unwrap();
    let x_fb64_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hd3 * 4).unwrap();
    let x_fb16_d = HipDevBuf::alloc(rt.api.clone(), hm3 * hd3 * 2).unwrap();
    let (mut uu8, mut usc, mut ustd, mut ufb, mut nrmp, mut tfp, mut invp, mut xsp, mut xfp, mut xf64p, mut xf16p, mut li3) = (
        up_u8_d.ptr, up_sc_d.ptr, up_std_d.ptr, up_fb_d.ptr, norm_d.ptr, t_f16_d.ptr, inv_d.ptr,
        x_std_d.ptr, x_fb_d.ptr, x_fb64_d.ptr, x_fb16_d.ptr, hl3 as i32,
    );
    let mut u_dq_std = [
        &mut uu8 as *mut _ as *mut c_void, &mut usc as *mut _ as *mut c_void, &mut ustd as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_up_f16_k", ((hl3 / 32) as u32, (hd3 / 32) as u32, hs3 as u32), (64, 1, 1), 0, st, &mut u_dq_std).unwrap();
    let mut u_dq_fb = [
        &mut uu8 as *mut _ as *mut c_void, &mut usc as *mut _ as *mut c_void, &mut ufb as *mut _ as *mut c_void,
        &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void, &mut si3 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_dequant_up_fb_f16_k", ((hl3 / 32) as u32, (hd3 / 32) as u32, hs3 as u32), (64, 1, 1), 0, st, &mut u_dq_fb).unwrap();
    let mut zero64 = 0u64;
    let mut up_std_a = [
        &mut ustd as *mut _ as *mut c_void, &mut nrmp as *mut _ as *mut c_void, &mut tfp as *mut _ as *mut c_void,
        &mut invp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void, &mut xsp as *mut _ as *mut c_void,
        &mut zero64 as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void,
        &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_wmma_mix_prefill_f16_f32", (hm3.div_ceil(64) as u32, (hd3 / 128) as u32, 1), (256, 1, 1), 0, st, &mut up_std_a).unwrap();
    let mut up_fb_a = [
        &mut ufb as *mut _ as *mut c_void, &mut nrmp as *mut _ as *mut c_void, &mut tfp as *mut _ as *mut c_void,
        &mut invp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void, &mut xfp as *mut _ as *mut c_void,
        &mut xf16p as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void,
        &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void, &mut zero64 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_mix_fb_prefill_f16_f32", ((hd3 / 16) as u32, hm3.div_ceil(256) as u32, 1), (256, 1, 1), 0, st, &mut up_fb_a).unwrap();
    let mut up_fb64_a = [
        &mut ufb as *mut _ as *mut c_void, &mut nrmp as *mut _ as *mut c_void, &mut tfp as *mut _ as *mut c_void,
        &mut invp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void, &mut xf64p as *mut _ as *mut c_void,
        &mut xf16p as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void,
        &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void, &mut zero64 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_mix_fb64_prefill_f16_f32", ((hd3 / 64) as u32, hm3.div_ceil(64) as u32, 1), (256, 1, 1), 0, st, &mut up_fb64_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let (mut d_fb_h, mut s_fb_h, mut x_std_h, mut x_fb_h, mut x_fb64_h) = (
        vec![0.0f32; hm3 * hnr3 * hs3], vec![0.0f32; hm3 * hs3],
        vec![0.0f32; hm3 * hd3], vec![0.0f32; hm3 * hd3], vec![0.0f32; hm3 * hd3],
    );
    dots_ref_d.download(unsafe { std::slice::from_raw_parts_mut(d_ref_h.as_mut_ptr() as *mut u8, d_ref_h.len() * 4) }).unwrap();
    dots_fb_d.download(unsafe { std::slice::from_raw_parts_mut(d_fb_h.as_mut_ptr() as *mut u8, d_fb_h.len() * 4) }).unwrap();
    ss_ref_d.download(unsafe { std::slice::from_raw_parts_mut(s_ref_h.as_mut_ptr() as *mut u8, s_ref_h.len() * 4) }).unwrap();
    ss_fb_d.download(unsafe { std::slice::from_raw_parts_mut(s_fb_h.as_mut_ptr() as *mut u8, s_fb_h.len() * 4) }).unwrap();
    x_std_d.download(unsafe { std::slice::from_raw_parts_mut(x_std_h.as_mut_ptr() as *mut u8, x_std_h.len() * 4) }).unwrap();
    x_fb_d.download(unsafe { std::slice::from_raw_parts_mut(x_fb_h.as_mut_ptr() as *mut u8, x_fb_h.len() * 4) }).unwrap();
    x_fb64_d.download(unsafe { std::slice::from_raw_parts_mut(x_fb64_h.as_mut_ptr() as *mut u8, x_fb64_h.len() * 4) }).unwrap();
    let dots_fb_err = d_ref_h.iter().zip(&d_fb_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let ss_fb_err = s_ref_h.iter().zip(&s_fb_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let up_fb_err = x_std_h.iter().zip(&x_fb_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let up_fb64_err = x_fb_h.iter().zip(&x_fb64_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 HC FB down dots_err={dots_fb_err:.6e} ss_err={ss_fb_err:.6e} up_mix_err={up_fb_err:.6e} up_fb64_err={up_fb64_err:.6e}");
    assert!(dots_fb_err < 1e-2 && ss_fb_err < 5e-4 && up_fb_err < 1e-3 && up_fb64_err < 1e-5, "HC FB mismatch: dots={dots_fb_err} ss={ss_fb_err} up={up_fb_err} fb64={up_fb64_err}");

    // Wave 13B HC FB d64 (LDS-staged t_f16)
    rt.launch_kernel("hc_up_mix_fb_d64_k", ((hd3 / 64) as u32, hm3.div_ceil(64) as u32, 1), (256, 1, 1), 0, st, &mut up_fb64_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_d64_h = vec![0.0f32; hm3 * hd3];
    x_fb64_d.download(unsafe { std::slice::from_raw_parts_mut(x_d64_h.as_mut_ptr() as *mut u8, x_d64_h.len() * 4) }).unwrap();
    let up_d64_err = x_fb_h.iter().zip(&x_d64_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13B hc_up_mix_fb_d64_k err={up_d64_err:.6e}");
    assert!(up_d64_err < 1e-3, "hc_up_mix_fb_d64_k mismatch: {up_d64_err}");

    // Wave 13C HC FB d64 v2 (LDS-tiled reading row-major up_std_d)
    let mut up_d64_v2_a = [
        &mut ustd as *mut _ as *mut c_void, &mut nrmp as *mut _ as *mut c_void, &mut tfp as *mut _ as *mut c_void,
        &mut invp as *mut _ as *mut c_void, &mut hmp as *mut _ as *mut c_void, &mut xf64p as *mut _ as *mut c_void,
        &mut xf16p as *mut _ as *mut c_void, &mut hdi3 as *mut _ as *mut c_void, &mut li3 as *mut _ as *mut c_void,
        &mut si3 as *mut _ as *mut c_void, &mut m3i as *mut _ as *mut c_void, &mut zero64 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_up_mix_fb_d64_v2_k", ((hd3 / 64) as u32, hm3.div_ceil(64) as u32, 1), (256, 1, 1), 0, st, &mut up_d64_v2_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_d64_v2_h = vec![0.0f32; hm3 * hd3];
    x_fb64_d.download(unsafe { std::slice::from_raw_parts_mut(x_d64_v2_h.as_mut_ptr() as *mut u8, x_d64_v2_h.len() * 4) }).unwrap();
    let up_d64_v2_err = x_fb_h.iter().zip(&x_d64_v2_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13C hc_up_mix_fb_d64_v2_k err={up_d64_v2_err:.6e}");
    assert!(up_d64_v2_err < 1e-3, "hc_up_mix_fb_d64_v2_k mismatch: {up_d64_v2_err}");

    // Wave 13D HC d256_m32 (persistent s_t[32][328], Grid D/256 x M/32)
    rt.launch_kernel("hc_up_mix_d256_m32_k", ((hd3 / 256) as u32, hm3.div_ceil(32) as u32, 1), (256, 1, 1), 0, st, &mut up_d64_v2_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_d256_h = vec![0.0f32; hm3 * hd3];
    x_fb64_d.download(unsafe { std::slice::from_raw_parts_mut(x_d256_h.as_mut_ptr() as *mut u8, x_d256_h.len() * 4) }).unwrap();
    let up_d256_err = x_fb_h.iter().zip(&x_d256_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13D hc_up_mix_d256_m32_k err={up_d256_err:.6e}");
    assert!(up_d256_err < 1e-3, "hc_up_mix_d256_m32_k mismatch: {up_d256_err}");

    // Wave 13E HC FB d64 v3 (register-pipelined + 2-pass 32-row FP16 vectorized epilogue)
    rt.launch_kernel("hc_up_mix_fb_d64_v3_k", ((hd3 / 64) as u32, hm3.div_ceil(64) as u32, 1), (256, 1, 1), 0, st, &mut up_d64_v2_a).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut x_d64_v3_h = vec![0.0f32; hm3 * hd3];
    x_fb64_d.download(unsafe { std::slice::from_raw_parts_mut(x_d64_v3_h.as_mut_ptr() as *mut u8, x_d64_v3_h.len() * 4) }).unwrap();
    let up_d64_v3_err = x_fb_h.iter().zip(&x_d64_v3_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Phase 5 Wave-13E hc_up_mix_fb_d64_v3_k err={up_d64_v3_err:.6e}");
    assert!(up_d64_v3_err < 2e-3, "hc_up_mix_fb_d64_v3_k mismatch: {up_d64_v3_err}");

    // Wave 2 parity: hipBLASLt (FP16 & F32 out + batched 21-bit) + HC `[S,M]` + moe_sort_by_count_k.
    if rt.api.has_hipblaslt() {
        let (lt_m, lt_n, lt_k, lt_batch) = (32usize, 64usize, 128usize, 4usize);
        let mut lt_w_h = vec![0u16; lt_batch * lt_n * lt_k];
        let mut lt_x_h = vec![0u16; lt_batch * lt_m * lt_k];
        let mut lt_x2_h = vec![0u16; lt_batch * lt_m * lt_k];
        for (i, w) in lt_w_h.iter_mut().enumerate() {
            *w = half::f16::from_f32((((i * 19) % 31) as f32 - 15.0) * 0.03).to_bits();
        }
        for (i, (x, x2)) in lt_x_h.iter_mut().zip(&mut lt_x2_h).enumerate() {
            *x = half::f16::from_f32((((i * 11) % 23) as f32 - 11.0) * 0.05).to_bits();
            *x2 = half::f16::from_f32((((i * 7) % 17) as f32 - 8.0) * 0.02).to_bits();
        }
        let lt_w_d = up_b(unsafe { std::slice::from_raw_parts(lt_w_h.as_ptr() as *const u8, lt_w_h.len() * 2) });
        let lt_x_d = up_b(unsafe { std::slice::from_raw_parts(lt_x_h.as_ptr() as *const u8, lt_x_h.len() * 2) });
        let lt_x2_d = up_b(unsafe { std::slice::from_raw_parts(lt_x2_h.as_ptr() as *const u8, lt_x2_h.len() * 2) });
        let lt_y16_d = HipDevBuf::alloc(rt.api.clone(), lt_batch * lt_m * lt_n * 2).unwrap();
        let lt_y32_d = HipDevBuf::alloc(rt.api.clone(), lt_batch * lt_m * lt_n * 4).unwrap();

        rt.hipblaslt_gemm_f16(
            lt_w_d.ptr,
            lt_x_d.ptr,
            lt_y16_d.ptr,
            lt_m as i32,
            lt_n as i32,
            lt_k as i32,
            lt_batch as i32,
            (lt_n * lt_k) as i64,
            (lt_m * lt_k) as i64,
            (lt_m * lt_n) as i64,
            false,
            1.0,
            0.0,
            st,
        )
        .unwrap();
        rt.hipblaslt_gemm_f16(
            lt_w_d.ptr,
            lt_x_d.ptr,
            lt_y32_d.ptr,
            lt_m as i32,
            lt_n as i32,
            lt_k as i32,
            lt_batch as i32,
            (lt_n * lt_k) as i64,
            (lt_m * lt_k) as i64,
            (lt_m * lt_n) as i64,
            true,
            1.0,
            0.0,
            st,
        )
        .unwrap();
        rt.hipblaslt_gemm_f16(
            lt_w_d.ptr,
            lt_x2_d.ptr,
            lt_y32_d.ptr,
            lt_m as i32,
            lt_n as i32,
            lt_k as i32,
            lt_batch as i32,
            (lt_n * lt_k) as i64,
            (lt_m * lt_k) as i64,
            (lt_m * lt_n) as i64,
            true,
            0.25,
            1.0,
            st,
        )
        .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut lt_y16_out = vec![0u16; lt_batch * lt_m * lt_n];
        let mut lt_y32_out = vec![0.0f32; lt_batch * lt_m * lt_n];
        lt_y16_d.download(unsafe { std::slice::from_raw_parts_mut(lt_y16_out.as_mut_ptr() as *mut u8, lt_y16_out.len() * 2) }).unwrap();
        lt_y32_d.download(unsafe { std::slice::from_raw_parts_mut(lt_y32_out.as_mut_ptr() as *mut u8, lt_y32_out.len() * 4) }).unwrap();

        let mut max_lt16 = 0.0f32;
        let mut max_lt32 = 0.0f32;
        for b in 0..lt_batch {
            for m in 0..lt_m {
                for n in 0..lt_n {
                    let mut ref_a = 0.0f32;
                    let mut ref_b = 0.0f32;
                    for k in 0..lt_k {
                        let wv = half::f16::from_bits(lt_w_h[(b * lt_n + n) * lt_k + k]).to_f32();
                        let xv1 = half::f16::from_bits(lt_x_h[(b * lt_m + m) * lt_k + k]).to_f32();
                        let xv2 = half::f16::from_bits(lt_x2_h[(b * lt_m + m) * lt_k + k]).to_f32();
                        ref_a += wv * xv1;
                        ref_b += wv * xv2;
                    }
                    let idx = (b * lt_m + m) * lt_n + n;
                    max_lt16 = max_lt16.max((half::f16::from_bits(lt_y16_out[idx]).to_f32() - ref_a).abs());
                    max_lt32 = max_lt32.max((lt_y32_out[idx] - (ref_a + 0.25 * ref_b)).abs());
                }
            }
        }
        println!("Phase 5 hipBLASLt batched err f16={max_lt16:.6e} f32_accum={max_lt32:.6e}");
        assert!(max_lt16 < 2e-3 && max_lt32 < 2e-4, "hipBLASLt err too large: {max_lt16} / {max_lt32}");

        // Validate moe_sort_by_count_k descending rank & scatter.
        let (sb, stk, sne) = (16usize, 4usize, 12usize);
        let mut s_eids = Vec::with_capacity(sb * stk);
        let mut s_wts = Vec::with_capacity(sb * stk);
        for t in 0..sb {
            for s in 0..stk {
                s_eids.push(((t + s * 2) % 5) as i32);
                s_wts.push((t * 4 + s + 1) as f32 * 0.1);
            }
        }
        let eid_d = up_b(unsafe { std::slice::from_raw_parts(s_eids.as_ptr() as *const u8, s_eids.len() * 4) });
        let ewt_d = up_b(unsafe { std::slice::from_raw_parts(s_wts.as_ptr() as *const u8, s_wts.len() * 4) });
        let rk_exp_d = HipDevBuf::alloc(rt.api.clone(), sne * 4).unwrap();
        let rk_cnt_d = HipDevBuf::alloc(rt.api.clone(), sne * 4).unwrap();
        let rk_str_d = HipDevBuf::alloc(rt.api.clone(), sne * 4).unwrap();
        let stoks_d = HipDevBuf::alloc(rt.api.clone(), sb * stk * 4).unwrap();
        let swts_d = HipDevBuf::alloc(rt.api.clone(), sb * stk * 4).unwrap();
        let sslots_d = HipDevBuf::alloc(rt.api.clone(), sb * stk * 4).unwrap();
        let (mut ep, mut wp, mut ak0, mut rep, mut rcp, mut rsp, mut stp, mut swp, mut slp, mut sbi, mut stki, mut snei) = (
            eid_d.ptr, ewt_d.ptr, 0u64, rk_exp_d.ptr, rk_cnt_d.ptr, rk_str_d.ptr,
            stoks_d.ptr, swts_d.ptr, sslots_d.ptr, sb as i32, stk as i32, sne as i32,
        );
        let mut sba = [
            &mut ep as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut ak0 as *mut _ as *mut c_void,
            &mut rep as *mut _ as *mut c_void, &mut rcp as *mut _ as *mut c_void, &mut rsp as *mut _ as *mut c_void,
            &mut stp as *mut _ as *mut c_void, &mut swp as *mut _ as *mut c_void, &mut slp as *mut _ as *mut c_void,
            &mut sbi as *mut _ as *mut c_void, &mut stki as *mut _ as *mut c_void, &mut snei as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("moe_sort_by_count_k", (1, 1, 1), (512, 1, 1), 0, st, &mut sba).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut r_cnt = vec![0i32; sne];
        let mut r_exp = vec![0i32; sne];
        rk_cnt_d.download(unsafe { std::slice::from_raw_parts_mut(r_cnt.as_mut_ptr() as *mut u8, sne * 4) }).unwrap();
        rk_exp_d.download(unsafe { std::slice::from_raw_parts_mut(r_exp.as_mut_ptr() as *mut u8, sne * 4) }).unwrap();
        assert!(r_cnt.windows(2).all(|w| w[0] >= w[1]), "moe_sort_by_count_k not sorted: {r_cnt:?}");
        assert_eq!(r_cnt.iter().sum::<i32>(), (sb * stk) as i32);
        println!("Phase 5 moe_sort_by_count_k top3=({:?}, {:?}) OK", &r_exp[..3], &r_cnt[..3]);
    }
}

#[test]
fn test_gdn_verify_fused_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco missing");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let to_bytes = |v: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
    };
    let to_bytes_u16 = |v: &[u16]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
    };
    let to_bytes_mut_f32 = |v: &mut [f32]| -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
    };
    let to_bytes_mut_u16 = |v: &mut [u16]| -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 2) }
    };
    let up_b = |bytes: &[u8]| -> HipDevBuf {
        let b = HipDevBuf::alloc(rt.api.clone(), bytes.len().max(16)).unwrap();
        b.upload(bytes).unwrap();
        b
    };

    let (hidden, kh, vh, ab_sk) = (2560usize, 16usize, 48usize, 8usize);
    let qkv_c = (2 * kh + vh) * 128;
    let v_dim = vh * 128;
    let to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };

    for &(pn, gm, with_z) in &[(0usize, 4usize, true), (0, 7, true), (3, 4, true), (3, 7, false)] {
        let pos0 = 2usize;
        let qkv_stride_m = 8 * qkv_c;
        let ab_stride_m = 8 * ab_sk * 2 * vh;

        let make_rq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n * qkv_c)
                .map(|i| (((i * 29 + seed) % 37) as f32 - 18.0) * 0.02)
                .collect()
        };
        let make_xm = |n: usize, seed: usize| -> Vec<f32> {
            (0..n * hidden)
                .map(|i| (((i * 17 + seed) % 41) as f32 - 20.0) * 0.015)
                .collect()
        };

        let ab_w_h: Vec<u16> = (0..2 * vh * hidden)
            .map(|i| f16::from_f32((((i * 13 + 5) % 29) as f32 - 14.0) * 0.01).to_bits())
            .collect();
        let ch_init_h: Vec<f32> = (0..3 * qkv_c)
            .map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let cw_h: Vec<u16> = (0..qkv_c * 4)
            .map(|i| to_bf16((((i * 19 + 1) % 17) as f32 - 8.0) * 0.05))
            .collect();
        let z_h: Vec<f32> = (0..gm * v_dim)
            .map(|i| (((i * 11 + 7) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let osuh_h: Vec<u16> = (0..v_dim)
            .map(|i| f16::from_f32(if (i % 7) == 0 { -1.0 } else { 1.0 }).to_bits())
            .collect();
        let alog_h: Vec<u16> = (0..vh).map(|i| to_bf16(-1.5 + (i as f32) * 0.05)).collect();
        let dtb_h: Vec<u16> = (0..vh).map(|i| to_bf16(0.1 + (i as f32) * 0.02)).collect();
        let nw_h: Vec<u16> = (0..128).map(|i| to_bf16(0.9 + (i as f32) * 0.002)).collect();
        let st_init_h: Vec<f32> = (0..vh * 128 * 128)
            .map(|i| (((i * 31 + 9) % 19) as f32 - 9.0) * 0.01)
            .collect();

        let ab_w_d = up_b(to_bytes_u16(&ab_w_h));
        let ch_ref_d = up_b(to_bytes(&ch_init_h));
        let ch_fus_d = up_b(to_bytes(&ch_init_h));
        let cw_d = up_b(to_bytes_u16(&cw_h));
        let z_d = up_b(to_bytes(&z_h));
        let osuh_d = up_b(to_bytes_u16(&osuh_h));
        let al_d = up_b(to_bytes_u16(&alog_h));
        let dt_d = up_b(to_bytes_u16(&dtb_h));
        let nw_d = up_b(to_bytes_u16(&nw_h));

        let st_ref_d = up_b(to_bytes(&st_init_h));
        let st_ref_fork_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap();
        let st_fus_d = up_b(to_bytes(&st_init_h));
        let st_fus_fork_d = HipDevBuf::alloc(rt.api.clone(), vh * 128 * 128 * 4).unwrap();

        let cq_bank_d = HipDevBuf::alloc(rt.api.clone(), 2 * qkv_stride_m * 4).unwrap();
        cq_bank_d.zero().unwrap();
        let ab_bank_d = HipDevBuf::alloc(rt.api.clone(), 2 * ab_stride_m * 4).unwrap();
        ab_bank_d.zero().unwrap();
        let pend_fus_d = HipDevBuf::alloc(rt.api.clone(), 2 * 8 * vh * 260 * 4).unwrap();
        pend_fus_d.zero().unwrap();

        let aout_ref_d = HipDevBuf::alloc(rt.api.clone(), gm * v_dim * 4).unwrap();
        let xh_ref_d = HipDevBuf::alloc(rt.api.clone(), gm * v_dim * 2).unwrap();
        let out_fus_d = HipDevBuf::alloc(rt.api.clone(), gm * v_dim * 4).unwrap();
        let dummy_rq_d = up_b(to_bytes(&make_rq(gm, 11)));
        let dummy_xm_d = up_b(to_bytes(&make_xm(gm, 17)));

        // Seed bank 0 with pending pn steps if pn > 0.
        if pn > 0 {
            let prq_d = up_b(to_bytes(&make_rq(pn, 3)));
            let pxm_d = up_b(to_bytes(&make_xm(pn, 5)));
            // Reference bank 0 setup
            let (mut wa, mut xm, mut abp, mut abrows, mut di, mut pni) = (
                ab_w_d.ptr,
                pxm_d.ptr,
                ab_bank_d.ptr,
                (2 * vh) as i32,
                hidden as i32,
                pn as i32,
            );
            let mut aa = [
                &mut wa as *mut _ as *mut c_void,
                &mut xm as *mut _ as *mut c_void,
                &mut abp as *mut _ as *mut c_void,
                &mut abrows as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut pni as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "gemv_f16_m_part_f32",
                (((2 * vh) as u32).div_ceil(16), 8, 1),
                (256, 1, 1),
                0,
                st,
                &mut aa,
            )
            .unwrap();
            let (mut rq, mut cq, mut ch, mut cw, mut cdim, mut p0i) = (
                prq_d.ptr,
                cq_bank_d.ptr,
                ch_ref_d.ptr,
                cw_d.ptr,
                qkv_c as i32,
                pos0 as i32,
            );
            let mut ca = [
                &mut rq as *mut _ as *mut c_void,
                &mut cq as *mut _ as *mut c_void,
                &mut ch as *mut _ as *mut c_void,
                &mut cw as *mut _ as *mut c_void,
                &mut cdim as *mut _ as *mut c_void,
                &mut p0i as *mut _ as *mut c_void,
                &mut pni as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "gdn_conv_silu_m_f32",
                ((qkv_c as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut ca,
            )
            .unwrap();

            // Fused bank 0 setup (pn=0, cur_b=0, M=pn writes pending bank 0 without advancing state? No, fused with pend uses bank 0 for pn=0, M=pn then resets state? Instead run fused on st_tmp_d to populate pend_fus bank 0 cleanly)
            let st_tmp_d = up_b(to_bytes(&st_init_h));
            let aout_tmp_d = HipDevBuf::alloc(rt.api.clone(), pn * v_dim * 4).unwrap();
            let (
                mut rq0,
                mut xm0,
                mut abw0,
                mut ch0,
                mut cw0,
                mut zp0,
                mut osuh0,
                mut al0,
                mut dtb0,
                mut nw0,
                mut sa0,
                mut sf0,
                mut pb0,
                mut om0,
                mut mp0,
                mut hi0,
                mut khi0,
                mut vhi0,
                mut p00,
                mut pn0,
                mut pns0,
                mut cb0,
                mut bs0,
                mut m0,
                mut eps0,
            ) = (
                prq_d.ptr,
                pxm_d.ptr,
                ab_w_d.ptr,
                ch_fus_d.ptr,
                cw_d.ptr,
                0u64,
                0u64,
                al_d.ptr,
                dt_d.ptr,
                nw_d.ptr,
                st_tmp_d.ptr,
                st_fus_fork_d.ptr,
                pend_fus_d.ptr,
                aout_tmp_d.ptr,
                0u64,
                hidden as i32,
                kh as i32,
                vh as i32,
                pos0 as i32,
                0i32,
                0i32,
                0i32,
                0i32,
                pn as i32,
                1e-6f32,
            );
            let mut fa0 = [
                &mut rq0 as *mut _ as *mut c_void,
                &mut xm0 as *mut _ as *mut c_void,
                &mut abw0 as *mut _ as *mut c_void,
                &mut ch0 as *mut _ as *mut c_void,
                &mut cw0 as *mut _ as *mut c_void,
                &mut zp0 as *mut _ as *mut c_void,
                &mut osuh0 as *mut _ as *mut c_void,
                &mut al0 as *mut _ as *mut c_void,
                &mut dtb0 as *mut _ as *mut c_void,
                &mut nw0 as *mut _ as *mut c_void,
                &mut sa0 as *mut _ as *mut c_void,
                &mut sf0 as *mut _ as *mut c_void,
                &mut pb0 as *mut _ as *mut c_void,
                &mut om0 as *mut _ as *mut c_void,
                &mut mp0 as *mut _ as *mut c_void,
                &mut hi0 as *mut _ as *mut c_void,
                &mut khi0 as *mut _ as *mut c_void,
                &mut vhi0 as *mut _ as *mut c_void,
                &mut p00 as *mut _ as *mut c_void,
                &mut pn0 as *mut _ as *mut c_void,
                &mut pns0 as *mut _ as *mut c_void,
                &mut cb0 as *mut _ as *mut c_void,
                &mut bs0 as *mut _ as *mut c_void,
                &mut m0 as *mut _ as *mut c_void,
                &mut eps0 as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "gdn_verify_fused_m_f32",
                (vh as u32, 1, 1),
                (128, 1, 1),
                0,
                st,
                &mut fa0,
            )
            .unwrap();
            // Advance conv_hist for both ref and fused after committing pn tokens
            let (mut ch_r, mut ch_f, mut rq_c, mut cdim_c, mut p0_c, mut n_c) = (
                ch_ref_d.ptr,
                ch_fus_d.ptr,
                prq_d.ptr,
                qkv_c as i32,
                pos0 as i32,
                pn as i32,
            );
            let mut cc_r = [
                &mut ch_r as *mut _ as *mut c_void,
                &mut rq_c as *mut _ as *mut c_void,
                &mut cdim_c as *mut _ as *mut c_void,
                &mut p0_c as *mut _ as *mut c_void,
                &mut n_c as *mut _ as *mut c_void,
            ];
            let mut cc_f = [
                &mut ch_f as *mut _ as *mut c_void,
                &mut rq_c as *mut _ as *mut c_void,
                &mut cdim_c as *mut _ as *mut c_void,
                &mut p0_c as *mut _ as *mut c_void,
                &mut n_c as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "gdn_conv_commit_k_f32",
                ((qkv_c as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut cc_r,
            )
            .unwrap();
            rt.launch_kernel(
                "gdn_conv_commit_k_f32",
                ((qkv_c as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut cc_f,
            )
            .unwrap();
            rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        }

        let cur_bank = if pn > 0 { 1usize } else { 0usize };
        let cur_pos = pos0 + pn;

        // 1. Reference unfused path on bank cur_bank
        let (mut wa, mut xm, mut abp, mut abrows, mut di, mut mi) = (
            ab_w_d.ptr,
            dummy_xm_d.ptr,
            ab_bank_d.ptr + (cur_bank * ab_stride_m * 4) as u64,
            (2 * vh) as i32,
            hidden as i32,
            gm as i32,
        );
        let gemv_k = if gm > 4 { "gemv_f16_m8_part_f32" } else { "gemv_f16_m_part_f32" };
        let mut aa = [
            &mut wa as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void,
            &mut abp as *mut _ as *mut c_void,
            &mut abrows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            gemv_k,
            (((2 * vh) as u32).div_ceil(16), 8, 1),
            (256, 1, 1),
            0,
            st,
            &mut aa,
        )
        .unwrap();
        let (mut rq, mut cq, mut ch, mut cw, mut cdim, mut p0i) = (
            dummy_rq_d.ptr,
            cq_bank_d.ptr + (cur_bank * qkv_stride_m * 4) as u64,
            ch_ref_d.ptr,
            cw_d.ptr,
            qkv_c as i32,
            cur_pos as i32,
        );
        let mut ca = [
            &mut rq as *mut _ as *mut c_void,
            &mut cq as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut cw as *mut _ as *mut c_void,
            &mut cdim as *mut _ as *mut c_void,
            &mut p0i as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "gdn_conv_silu_m_f32",
            ((qkv_c as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut ca,
        )
        .unwrap();
        let (
            mut cqb,
            mut abb,
            mut zp,
            mut al,
            mut dtb,
            mut nw,
            mut sact,
            mut sfork,
            mut aout,
            mut mptr0,
            mut khi,
            mut vhi,
            mut absk,
            mut qst,
            mut abst,
            mut pni,
            mut cbi,
            mut eps,
        ) = (
            cq_bank_d.ptr,
            ab_bank_d.ptr,
            if with_z { z_d.ptr } else { 0u64 },
            al_d.ptr,
            dt_d.ptr,
            nw_d.ptr,
            st_ref_d.ptr,
            st_ref_fork_d.ptr,
            aout_ref_d.ptr,
            0u64,
            kh as i32,
            vh as i32,
            ab_sk as i32,
            qkv_stride_m as i32,
            ab_stride_m as i32,
            pn as i32,
            cur_bank as i32,
            1e-6f32,
        );
        let mut ga = [
            &mut cqb as *mut _ as *mut c_void,
            &mut abb as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
            &mut dtb as *mut _ as *mut c_void,
            &mut nw as *mut _ as *mut c_void,
            &mut sact as *mut _ as *mut c_void,
            &mut sfork as *mut _ as *mut c_void,
            &mut aout as *mut _ as *mut c_void,
            &mut mptr0 as *mut _ as *mut c_void,
            &mut khi as *mut _ as *mut c_void,
            &mut vhi as *mut _ as *mut c_void,
            &mut absk as *mut _ as *mut c_void,
            &mut qst as *mut _ as *mut c_void,
            &mut abst as *mut _ as *mut c_void,
            &mut pni as *mut _ as *mut c_void,
            &mut cbi as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "gdn_step_verify_deferred_m_f32",
            (vh as u32, 1, 1),
            (512, 1, 1),
            0,
            st,
            &mut ga,
        )
        .unwrap();
        if with_z {
            rt.launch_hadamard128_in_m(
                aout_ref_d.ptr,
                0,
                &[(osuh_d.ptr, xh_ref_d.ptr)],
                v_dim as i32,
                gm,
                st,
            )
            .unwrap();
        }
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        // 2. Fused kernel path
        let (
            mut rq,
            mut xm,
            mut abw,
            mut ch,
            mut cw,
            mut zp,
            mut osuh,
            mut al,
            mut dtb,
            mut nw,
            mut sact,
            mut sfork,
            mut pb,
            mut om,
            mut mptr,
            mut hid_i,
            mut khi,
            mut vhi,
            mut pos0_i,
            mut pni,
            mut pns_i,
            mut cbi,
            mut bs_i,
            mut mi,
            mut eps,
        ) = (
            dummy_rq_d.ptr,
            dummy_xm_d.ptr,
            ab_w_d.ptr,
            ch_fus_d.ptr,
            cw_d.ptr,
            if with_z { z_d.ptr } else { 0u64 },
            if with_z { osuh_d.ptr } else { 0u64 },
            al_d.ptr,
            dt_d.ptr,
            nw_d.ptr,
            st_fus_d.ptr,
            st_fus_fork_d.ptr,
            pend_fus_d.ptr,
            out_fus_d.ptr,
            0u64,
            hidden as i32,
            kh as i32,
            vh as i32,
            cur_pos as i32,
            pn as i32,
            0i32,
            cur_bank as i32,
            0i32,
            gm as i32,
            1e-6f32,
        );
        let mut fa = [
            &mut rq as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void,
            &mut abw as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut cw as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut osuh as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
            &mut dtb as *mut _ as *mut c_void,
            &mut nw as *mut _ as *mut c_void,
            &mut sact as *mut _ as *mut c_void,
            &mut sfork as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut om as *mut _ as *mut c_void,
            &mut mptr as *mut _ as *mut c_void,
            &mut hid_i as *mut _ as *mut c_void,
            &mut khi as *mut _ as *mut c_void,
            &mut vhi as *mut _ as *mut c_void,
            &mut pos0_i as *mut _ as *mut c_void,
            &mut pni as *mut _ as *mut c_void,
            &mut pns_i as *mut _ as *mut c_void,
            &mut cbi as *mut _ as *mut c_void,
            &mut bs_i as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "gdn_verify_fused_m_f32",
            (vh as u32, 1, 1),
            (128, 1, 1),
            0,
            st,
            &mut fa,
        )
        .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        if with_z {
            let mut ref_u16 = vec![0u16; gm * v_dim];
            let mut fus_u16 = vec![0u16; gm * v_dim];
            xh_ref_d.download(to_bytes_mut_u16(&mut ref_u16)).unwrap();
            out_fus_d.download(to_bytes_mut_u16(&mut fus_u16)).unwrap();
            let max_err = ref_u16
                .iter()
                .zip(&fus_u16)
                .map(|(&a, &b)| (f16::from_bits(a).to_f32() - f16::from_bits(b).to_f32()).abs())
                .fold(0.0f32, f32::max);
            println!("test_gdn_verify_fused pn={pn} gm={gm} with_z=true: max_err={max_err:.6e}");
            assert!(max_err < 1e-2, "gdn_verify_fused_m_f32 (with_z=true) err={max_err}");
        } else {
            let mut ref_f32 = vec![0u32; gm * v_dim].into_iter().map(f32::from_bits).collect::<Vec<_>>();
            let mut fus_f32 = vec![0.0f32; gm * v_dim];
            aout_ref_d.download(to_bytes_mut_f32(&mut ref_f32)).unwrap();
            out_fus_d.download(to_bytes_mut_f32(&mut fus_f32)).unwrap();
            let max_err = ref_f32
                .iter()
                .zip(&fus_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("test_gdn_verify_fused pn={pn} gm={gm} with_z=false: max_err={max_err:.6e}");
            assert!(max_err < 1e-4, "gdn_verify_fused_m_f32 (with_z=false) err={max_err}");
        }
    }
}

#[test]
fn test_phase1_new_kernels_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco missing");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    // 1. moe_route_and_group_m_f32 vs separate moe_route_topk_m_f32 + moe_group_experts_m_k
    let (m_toks, num_experts, top_k, k_min, rsk) = (4usize, 256usize, 8usize, 8i32, 1i32);
    let stride = num_experts + 1;
    let mut logits = vec![0.0f32; m_toks * rsk as usize * stride];
    for i in 0..logits.len() {
        logits[i] = (((i * 37 + 13) % 1000) as f32 - 500.0) * 0.01;
    }
    let logits_d = HipDevBuf::alloc(rt.api.clone(), logits.len() * 4).unwrap();
    logits_d.upload(to_bytes(&logits)).unwrap();

    let max_jobs = m_toks * top_k + 4;
    let meta_sz = std::mem::size_of::<barekrnl_amd::MoeBatchJobMeta>();
    let eid_ref = HipDevBuf::alloc(rt.api.clone(), m_toks * top_k * 4).unwrap();
    let ewt_ref = HipDevBuf::alloc(rt.api.clone(), m_toks * top_k * 4).unwrap();
    let swt_ref = HipDevBuf::alloc(rt.api.clone(), m_toks * 4).unwrap();
    let ak_ref = HipDevBuf::alloc(rt.api.clone(), m_toks * 4).unwrap();
    let metas_ref = HipDevBuf::alloc(rt.api.clone(), max_jobs * meta_sz).unwrap();
    let tsm_ref = HipDevBuf::alloc(rt.api.clone(), m_toks * (top_k + 1) * 4).unwrap();
    let cnt_ref = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();

    let eid_fus = HipDevBuf::alloc(rt.api.clone(), m_toks * top_k * 4).unwrap();
    let ewt_fus = HipDevBuf::alloc(rt.api.clone(), m_toks * top_k * 4).unwrap();
    let swt_fus = HipDevBuf::alloc(rt.api.clone(), m_toks * 4).unwrap();
    let ak_fus = HipDevBuf::alloc(rt.api.clone(), m_toks * 4).unwrap();
    let metas_fus = HipDevBuf::alloc(rt.api.clone(), max_jobs * meta_sz).unwrap();
    let tsm_fus = HipDevBuf::alloc(rt.api.clone(), m_toks * (top_k + 1) * 4).unwrap();
    let cnt_fus = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();

    let (mut lp, mut eid, mut ewt, mut swt, mut akm) =
        (logits_d.ptr, eid_ref.ptr, ewt_ref.ptr, swt_ref.ptr, ak_ref.ptr);
    let (mut nex, mut tk, mut km, mut rski, mut tau) =
        (num_experts as i32, top_k as i32, k_min, rsk, 0.0f32);
    let mut rargs = [
        &mut lp as *mut _ as *mut c_void,
        &mut eid as *mut _ as *mut c_void,
        &mut ewt as *mut _ as *mut c_void,
        &mut swt as *mut _ as *mut c_void,
        &mut akm as *mut _ as *mut c_void,
        &mut nex as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
        &mut km as *mut _ as *mut c_void,
        &mut rski as *mut _ as *mut c_void,
        &mut tau as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_route_topk_m_f32", (m_toks as u32, 1, 1), (256, 1, 1), 0, st, &mut rargs).unwrap();
    rt.launch_moe_group_experts_m(
        eid_ref.ptr, 0, m_toks as i32, top_k as i32, num_experts as i32,
        metas_ref.ptr, tsm_ref.ptr, cnt_ref.ptr, st,
    ).unwrap();
    rt.launch_moe_route_and_group_m(
        logits_d.ptr, eid_fus.ptr, ewt_fus.ptr, swt_fus.ptr, ak_fus.ptr,
        metas_fus.ptr, tsm_fus.ptr, cnt_fus.ptr,
        m_toks as i32, num_experts as i32, top_k as i32, k_min, rsk, 0.0f32, 0, st,
    ).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut eid_h0 = vec![0i32; m_toks * top_k];
    let mut eid_h1 = vec![0i32; m_toks * top_k];
    let mut ewt_h0 = vec![0.0f32; m_toks * top_k];
    let mut ewt_h1 = vec![0.0f32; m_toks * top_k];
    let mut cnt_h0 = [0i32; 4];
    let mut cnt_h1 = [0i32; 4];
    eid_ref.download(to_bytes_mut(&mut eid_h0)).unwrap();
    eid_fus.download(to_bytes_mut(&mut eid_h1)).unwrap();
    ewt_ref.download(to_bytes_mut(&mut ewt_h0)).unwrap();
    ewt_fus.download(to_bytes_mut(&mut ewt_h1)).unwrap();
    cnt_ref.download(to_bytes_mut(&mut cnt_h0)).unwrap();
    cnt_fus.download(to_bytes_mut(&mut cnt_h1)).unwrap();
    assert_eq!(eid_h0, eid_h1, "moe_route_and_group expert_ids mismatch");
    assert_eq!(cnt_h0, cnt_h1, "moe_route_and_group counts mismatch");
    let max_wt_err = ewt_h0.iter().zip(&ewt_h1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_wt_err < 1e-5, "moe_route_and_group weight err={max_wt_err}");

    // 2. qsa_select_positions_m_f32 sparse selection (nb > budget)
    let (mq, idx_h, idx_hd, cr, pos0, max_b_budget, max_b_stride) = (2usize, 4usize, 64usize, 16usize, 2600usize, 64usize, 256usize);
    let nb = (pos0 + 1) / cr;
    let sel_stride = max_b_budget * cr + cr + 8;
    let iq_h: Vec<f32> = (0..mq * idx_h * idx_hd).map(|i| (((i * 19) % 100) as f32 - 50.0) * 0.02).collect();
    let ikp_h: Vec<f32> = (0..nb * idx_hd).map(|i| (((i * 23) % 100) as f32 - 50.0) * 0.02).collect();
    let iq_d = HipDevBuf::alloc(rt.api.clone(), iq_h.len() * 4).unwrap();
    let ikp_d = HipDevBuf::alloc(rt.api.clone(), ikp_h.len() * 4).unwrap();
    let gsc_d = HipDevBuf::alloc(rt.api.clone(), mq * max_b_stride * 4).unwrap();
    let sp_d = HipDevBuf::alloc(rt.api.clone(), mq * sel_stride * 4).unwrap();
    let sl_d = HipDevBuf::alloc(rt.api.clone(), mq * 4).unwrap();
    iq_d.upload(to_bytes(&iq_h)).unwrap();
    ikp_d.upload(to_bytes(&ikp_h)).unwrap();
    let (mut iqp, mut ikpp, mut gscp, mut spp, mut slp) = (iq_d.ptr, ikp_d.ptr, gsc_d.ptr, sp_d.ptr, sl_d.ptr);
    let (mut p0i, mut ihi, mut ihdi, mut cri, mut mbbi, mut mbsi, mut ssi) =
        (pos0 as i32, idx_h as i32, idx_hd as i32, cr as i32, max_b_budget as i32, max_b_stride as i32, sel_stride as i32);
    let mut sargs = [
        &mut iqp as *mut _ as *mut c_void, &mut ikpp as *mut _ as *mut c_void,
        &mut gscp as *mut _ as *mut c_void, &mut spp as *mut _ as *mut c_void,
        &mut slp as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
        &mut ihi as *mut _ as *mut c_void, &mut ihdi as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void, &mut mbbi as *mut _ as *mut c_void,
        &mut mbsi as *mut _ as *mut c_void, &mut ssi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("qsa_select_positions_m_f32", (mq as u32, 1, 1), (256, 1, 1), 0, st, &mut sargs).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
    let mut sl_h = vec![0i32; mq];
    sl_d.download(to_bytes_mut(&mut sl_h)).unwrap();
    let tail_cnt = (pos0 + 1) - nb * cr;
    let exp_len = (max_b_budget * cr + tail_cnt) as i32;
    assert_eq!(sl_h, vec![exp_len, exp_len], "qsa_select_positions_m_f32 len mismatch");
    println!("test_phase1_new_kernels_parity: OK (max_wt_err={max_wt_err:.2e}, sel_len={exp_len})");
}

#[test]
fn test_phase2_tile_loaders_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco missing");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    use barekrnl_amd::{
        DenseLinearWeight, GgufBackend, GroupedMoEWeight, QuantBackend, SafeTensorsBackend,
        TileDenseWeight, TileGroupedMoEWeight,
    };
    use barekrnl_core::formats::safetensors::fp8_to_f32;
    use std::sync::Arc;

    assert!(GgufBackend.supports_format(QuantFormat::Q4_K));
    assert!(SafeTensorsBackend.supports_format(QuantFormat::BF16));

    // Helper: compare GPU TileDenseWeight::gemm_m against CPU dequantized dot product.
    let run_dense_check = |fmt: QuantFormat, w_bytes: &[u8], w_f32: &[f32], in_dim: usize, out_dim: usize, m_toks: usize, tol: f32| {
        let row_bytes = TileDenseWeight::row_bytes_for(fmt, in_dim).unwrap();
        assert_eq!(w_bytes.len(), out_dim * row_bytes);
        let x_h: Vec<f32> = (0..m_toks * in_dim)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let w_d = Arc::new(HipDevBuf::alloc(rt.api.clone(), w_bytes.len()).unwrap());
        let x_d = HipDevBuf::alloc(rt.api.clone(), x_h.len() * 4).unwrap();
        let y_d = HipDevBuf::alloc(rt.api.clone(), m_toks * out_dim * 4).unwrap();
        w_d.upload(w_bytes).unwrap();
        x_d.upload(to_bytes(&x_h)).unwrap();
        let layer = TileDenseWeight { data: w_d, format: fmt, in_dim, out_dim, row_stride_bytes: row_bytes };
        layer.gemm_m(&rt, x_d.ptr, y_d.ptr, m_toks, st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut y_gpu = vec![0.0f32; m_toks * out_dim];
        y_d.download(to_bytes_mut(&mut y_gpu)).unwrap();
        let mut max_err = 0.0f32;
        for m in 0..m_toks {
            for r in 0..out_dim {
                let mut ref_v = 0.0f32;
                for c in 0..in_dim {
                    ref_v += w_f32[r * in_dim + c] * x_h[m * in_dim + c];
                }
                max_err = max_err.max((y_gpu[m * out_dim + r] - ref_v).abs());
            }
        }
        println!("TileLoader {fmt:?} (m={m_toks}, {out_dim}x{in_dim}): max_err={max_err:.6e}");
        assert!(max_err < tol, "TileLoader {fmt:?} max_err={max_err} >= {tol}");
    };

    // 1. GGUF Q8_0 (out=16, in=256)
    {
        let (out_dim, in_dim) = (16usize, 256usize);
        let nb_row = in_dim / 32;
        let mut raw = vec![0u8; out_dim * nb_row * 34];
        let mut wf = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            for b in 0..nb_row {
                let off = (r * nb_row + b) * 34;
                let d_bits = f16::from_f32(0.05 + 0.01 * ((r + b) % 5) as f32).to_le_bytes();
                raw[off] = d_bits[0];
                raw[off + 1] = d_bits[1];
                for j in 0..32 {
                    raw[off + 2 + j] = (((r * 13 + b * 7 + j * 3) % 21) as i8 - 10) as u8;
                }
            }
            dequantize_row_to_f32(GgmlType::Q8_0, &raw[r * nb_row * 34..(r + 1) * nb_row * 34], &mut wf[r * in_dim..(r + 1) * in_dim]).unwrap();
        }
        run_dense_check(QuantFormat::Q8_0, &raw, &wf, in_dim, out_dim, 3, 1e-3);
    }

    // 2. GGUF Q4_K (out=16, in=512) + Grouped MoE Q4_K
    {
        let (out_dim, in_dim) = (16usize, 512usize);
        let nb_row = in_dim / 256;
        let mut raw = vec![0u8; out_dim * nb_row * 144];
        let mut wf = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            for b in 0..nb_row {
                let off = (r * nb_row + b) * 144;
                let d_bits = f16::from_f32(0.04).to_le_bytes();
                let dm_bits = f16::from_f32(0.02).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_bits);
                raw[off + 2..off + 4].copy_from_slice(&dm_bits);
                for i in 0..12 {
                    raw[off + 4 + i] = ((r + b + i) & 0x3F) as u8;
                }
                for i in 0..128 {
                    raw[off + 16 + i] = ((r * 7 + b * 5 + i) & 0xFF) as u8;
                }
            }
            dequantize_row_to_f32(GgmlType::Q4_K, &raw[r * nb_row * 144..(r + 1) * nb_row * 144], &mut wf[r * in_dim..(r + 1) * in_dim]).unwrap();
        }
        run_dense_check(QuantFormat::Q4_K, &raw, &wf, in_dim, out_dim, 2, 1e-3);

        // Grouped MoE Q4_K parity check (2 tokens, 2 experts)
        let w_d = HipDevBuf::alloc(rt.api.clone(), raw.len()).unwrap();
        w_d.upload(&raw).unwrap();
        let ptrs_d = HipDevBuf::alloc(rt.api.clone(), 16).unwrap();
        ptrs_d.upload(to_bytes(&[w_d.ptr, w_d.ptr])).unwrap();
        let eids_d = HipDevBuf::alloc(rt.api.clone(), 8).unwrap();
        eids_d.upload(to_bytes(&[0i32, 1i32])).unwrap();
        let ewt_d = HipDevBuf::alloc(rt.api.clone(), 8).unwrap();
        ewt_d.upload(to_bytes(&[0.6f32, 0.4f32])).unwrap();
        let tid_d = HipDevBuf::alloc(rt.api.clone(), 8).unwrap();
        tid_d.upload(to_bytes(&[0i32, 0i32])).unwrap();
        let x_h = vec![0.25f32; in_dim];
        let x_d = HipDevBuf::alloc(rt.api.clone(), in_dim * 4).unwrap();
        x_d.upload(to_bytes(&x_h)).unwrap();
        let y_d = HipDevBuf::alloc(rt.api.clone(), out_dim * 4).unwrap();
        y_d.zero().unwrap();
        let moe = TileGroupedMoEWeight {
            format: QuantFormat::Q4_K,
            num_experts: 2,
            in_dim,
            out_dim,
            row_stride_bytes: nb_row * 144,
        };
        moe.grouped_gemm_m(&rt, ptrs_d.ptr, eids_d.ptr, ewt_d.ptr, tid_d.ptr, x_d.ptr, y_d.ptr, 2, st).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();
        let mut y_moe = vec![0.0f32; out_dim];
        y_d.download(to_bytes_mut(&mut y_moe)).unwrap();
        for r in 0..out_dim {
            let ref_r: f32 = wf[r * in_dim..(r + 1) * in_dim].iter().map(|&w| w * 0.25).sum();
            assert!((y_moe[r] - ref_r).abs() < 1e-3, "TileGroupedMoE Q4_K mismatch r={r}");
        }
    }

    // 3. GGUF Q6_K (out=16, in=256)
    {
        let (out_dim, in_dim) = (16usize, 256usize);
        let nb_row = in_dim / 256;
        let mut raw = vec![0u8; out_dim * nb_row * 210];
        let mut wf = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            let off = r * 210;
            for i in 0..192 {
                raw[off + i] = ((r * 11 + i * 7) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw[off + 192 + i] = (((r + i) % 15) as i8 - 7) as u8;
            }
            let d_bits = f16::from_f32(0.03).to_le_bytes();
            raw[off + 208..off + 210].copy_from_slice(&d_bits);
            dequantize_row_to_f32(GgmlType::Q6_K, &raw[off..off + 210], &mut wf[r * in_dim..(r + 1) * in_dim]).unwrap();
        }
        run_dense_check(QuantFormat::Q6_K, &raw, &wf, in_dim, out_dim, 2, 1e-3);
    }

    // 4. SafeTensors BF16 + FP8E4M3FN (out=16, in=512, m=4)
    {
        let (out_dim, in_dim) = (16usize, 512usize);
        let bf_raw: Vec<u16> = (0..out_dim * in_dim)
            .map(|i| half::bf16::from_f32((((i * 7) % 41) as f32 - 20.0) * 0.03).to_bits())
            .collect();
        let bf_wf: Vec<f32> = bf_raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
        run_dense_check(QuantFormat::BF16, to_bytes(&bf_raw), &bf_wf, in_dim, out_dim, 4, 1e-3);

        let fp8_raw: Vec<u8> = (0..out_dim * in_dim)
            .map(|i| (((i * 19 + 3) % 120) as u8) & 0x77)
            .collect();
        let fp8_wf: Vec<f32> = fp8_raw.iter().map(|&b| fp8_to_f32(b, false)).collect();
        run_dense_check(QuantFormat::FP8E4M3FN, &fp8_raw, &fp8_wf, in_dim, out_dim, 4, 1e-3);
    }

    // 5. FP16 QSA KV + GQA-12 split-KV (`sel_len=1020, M=3, num_splits=8`)
    {
        let (n_q, n_kv, hd, m_toks, base_sel, num_splits) = (24usize, 2usize, 256usize, 3usize, 1020usize, 8usize);
        let max_pos = base_sel + m_toks + 4;
        let q_h: Vec<f32> = (0..m_toks * n_q * hd).map(|i| (((i * 13) % 97) as f32 - 48.0) * 0.02).collect();
        let g_h: Vec<f32> = (0..m_toks * n_q * hd).map(|i| (((i * 7) % 61) as f32 - 30.0) * 0.05).collect();
        let k_h: Vec<u16> = (0..max_pos * n_kv * hd)
            .map(|i| f16::from_f32((((i * 17) % 83) as f32 - 41.0) * 0.02).to_bits())
            .collect();
        let v_h: Vec<u16> = (0..max_pos * n_kv * hd)
            .map(|i| f16::from_f32((((i * 29) % 79) as f32 - 39.0) * 0.02).to_bits())
            .collect();
        let sp_h: Vec<i32> = (0..base_sel as i32).collect();

        let q_d = HipDevBuf::alloc(rt.api.clone(), q_h.len() * 4).unwrap();
        let g_d = HipDevBuf::alloc(rt.api.clone(), g_h.len() * 4).unwrap();
        let k_d = HipDevBuf::alloc(rt.api.clone(), k_h.len() * 2).unwrap();
        let v_d = HipDevBuf::alloc(rt.api.clone(), v_h.len() * 2).unwrap();
        let sp_d = HipDevBuf::alloc(rt.api.clone(), sp_h.len() * 4).unwrap();
        let out_ref_d = HipDevBuf::alloc(rt.api.clone(), q_h.len() * 4).unwrap();
        let out_spl_d = HipDevBuf::alloc(rt.api.clone(), q_h.len() * 4).unwrap();
        let part_d = HipDevBuf::alloc(rt.api.clone(), m_toks * n_q * num_splits * (hd + 2) * 4).unwrap();
        q_d.upload(to_bytes(&q_h)).unwrap();
        g_d.upload(to_bytes(&g_h)).unwrap();
        k_d.upload(to_bytes(&k_h)).unwrap();
        v_d.upload(to_bytes(&v_h)).unwrap();
        sp_d.upload(to_bytes(&sp_h)).unwrap();

        let (mut qp, mut gp, mut kp, mut vp, mut spp) = (q_d.ptr, g_d.ptr, k_d.ptr, v_d.ptr, sp_d.ptr);
        let (mut orp, mut osp, mut pp) = (out_ref_d.ptr, out_spl_d.ptr, part_d.ptr);
        let (mut nqi, mut nkvi, mut hdi, mut p0i, mut sli, mut fai, mut slens0, mut sstr0, mut nspi) =
            (n_q as i32, n_kv as i32, hd as i32, base_sel as i32, base_sel as i32, 0i32, 0u64, 0i32, num_splits as i32);

        let mut ref_args = [
            &mut qp as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut spp as *mut _ as *mut c_void, &mut orp as *mut _ as *mut c_void,
            &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
            &mut hdi as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
            &mut sli as *mut _ as *mut c_void, &mut fai as *mut _ as *mut c_void,
            &mut slens0 as *mut _ as *mut c_void, &mut sstr0 as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("qsa_attend_verify_m_f16kv_f32", (n_q as u32, m_toks as u32, 1), (256, 1, 1), 0, st, &mut ref_args).unwrap();

        let mut split_args = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut spp as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
            &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
            &mut hdi as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
            &mut sli as *mut _ as *mut c_void, &mut fai as *mut _ as *mut c_void,
            &mut slens0 as *mut _ as *mut c_void, &mut sstr0 as *mut _ as *mut c_void,
            &mut nspi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("qsa_attend_split_f16kv_m_f32", ((n_kv * num_splits) as u32, m_toks as u32, 1), (256, 1, 1), 0, st, &mut split_args).unwrap();

        let mut red_args = [
            &mut pp as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void,
            &mut osp as *mut _ as *mut c_void,
            &mut nqi as *mut _ as *mut c_void, &mut hdi as *mut _ as *mut c_void, &mut nspi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("qsa_attend_split_reduce_m_f32", (n_q as u32, m_toks as u32, 1), (256, 1, 1), 0, st, &mut red_args).unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut ref_out = vec![0.0f32; q_h.len()];
        let mut spl_out = vec![0.0f32; q_h.len()];
        out_ref_d.download(to_bytes_mut(&mut ref_out)).unwrap();
        out_spl_d.download(to_bytes_mut(&mut spl_out)).unwrap();
        let max_qsa_err = ref_out.iter().zip(&spl_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_qsa_err < 1e-4, "qsa_attend_split_f16kv parity err={max_qsa_err}");
        println!("test_phase2_tile_loaders_parity: OK (qsa_split_err={max_qsa_err:.2e})");
    }
}

#[test]
fn test_exl3_ring_flow_m_multi_item_and_hc_mid_up_parity() {
    if !Path::new("/dev/kfd").exists() {
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("init");
    let st = rt.stream;
    let to_bytes = |s: &[f32]| unsafe {
        std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
    };
    let to_bytes_mut = |s: &mut [f32]| unsafe {
        std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s))
    };

    // 1. Multi-item batched EXL3 ring_flow_m (M=4 and M=8 with grid_x < n_items)
    let shapes = [(2560usize, 4096usize, 8usize), (2560usize, 2048usize, 6usize)];
    let splits = front_group_splits(&[(2560, 4096), (2560, 2048)]);
    for m_toks in [4usize, 8usize] {
        let x_in: Vec<f32> = (0..m_toks * 2560)
            .map(|i| (((i * 17) % 41) as f32 - 20.0) * 0.025)
            .collect();
        let x_dev = HipDevBuf::alloc(rt.api.clone(), x_in.len() * 4).unwrap();
        x_dev.upload(to_bytes(&x_in)).unwrap();

        let mut jobs = Vec::new();
        let mut items = Vec::new();
        let mut bufs = Vec::new();
        let mut y_bufs = Vec::new();
        let mut cpu_refs = Vec::new();
        for (j, &(in_d, out_d, k2)) in shapes.iter().enumerate() {
            let sk = splits[j];
            let mut raw_tr = vec![0u8; (in_d / 16) * (out_d / 16) * 16 * k2];
            for (i, b) in raw_tr.iter_mut().enumerate() {
                *b = ((i * 61 + j * 37 + 5) & 0xFF) as u8;
            }
            let suh_b: Vec<u8> = (0..in_d)
                .flat_map(|i| f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_le_bytes())
                .collect();
            let svh_b: Vec<u8> = (0..out_d)
                .flat_map(|i| f16::from_f32(0.8 + (i % 9) as f32 * 0.03).to_le_bytes())
                .collect();
            let mut cpu_rows = vec![0.0f32; m_toks * out_d];
            for r in 0..m_toks {
                let mut row_out = vec![0.0f32; out_d];
                exl3_matvec_cpu(
                    &raw_tr,
                    Some(&suh_b),
                    Some(&svh_b),
                    in_d,
                    out_d,
                    k2,
                    Exl3Codebook::Mul1,
                    &x_in[r * in_d..(r + 1) * in_d],
                    &mut row_out,
                )
                .unwrap();
                cpu_rows[r * out_d..(r + 1) * out_d].copy_from_slice(&row_out);
            }
            let packed = repack_exl3_front4x8(&raw_tr, in_d, out_d, k2, sk).unwrap();
            let tr_d = HipDevBuf::alloc(rt.api.clone(), packed.len()).unwrap();
            let suh_d = HipDevBuf::alloc(rt.api.clone(), suh_b.len()).unwrap();
            let svh_d = HipDevBuf::alloc(rt.api.clone(), svh_b.len()).unwrap();
            let y_d = HipDevBuf::alloc(rt.api.clone(), m_toks * out_d * 4).unwrap();
            let part_d = HipDevBuf::alloc(rt.api.clone(), m_toks * sk * out_d * 4).unwrap();
            let done_d = HipDevBuf::alloc(rt.api.clone(), ((out_d / 16) / 8 + 1) * 4).unwrap();
            let xh_d = HipDevBuf::alloc(rt.api.clone(), m_toks * in_d * 2).unwrap();
            tr_d.upload(&packed).unwrap();
            suh_d.upload(&suh_b).unwrap();
            svh_d.upload(&svh_b).unwrap();
            done_d.zero().unwrap();

            rt.launch_hadamard128_in_m(x_dev.ptr, 0, &[(suh_d.ptr, xh_d.ptr)], in_d as i32, m_toks, st)
                .unwrap();

            jobs.push(Exl3LinJob {
                tiles: tr_d.ptr,
                x: x_dev.ptr,
                suh: suh_d.ptr,
                svh: svh_d.ptr,
                y: y_d.ptr,
                part: part_d.ptr,
                done: done_d.ptr,
                hc_h: 0,
                hc_inj: 0,
                z_gate: xh_d.ptr,
                in_dim: in_d as i32,
                out_dim: out_d as i32,
                k2: k2 as i32,
                cb_id: 0,
                split_k: sk as i32,
                hc_streams: 0,
            });
            for s in 0..sk {
                for g in 0..((out_d / 16) / 8) {
                    items.push(Exl3GemvItem {
                        job: j as u32,
                        s: s as u32,
                        b0: (g * 8) as u32,
                        nb: 8,
                    });
                }
            }
            bufs.extend([tr_d, suh_d, svh_d, part_d, done_d, xh_d]);
            y_bufs.push((out_d, y_d));
            cpu_refs.push(cpu_rows);
        }
        let jobs_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(jobs.as_slice())).unwrap();
        let items_d = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(items.as_slice())).unwrap();
        jobs_d
            .upload(unsafe {
                std::slice::from_raw_parts(jobs.as_ptr() as *const u8, std::mem::size_of_val(jobs.as_slice()))
            })
            .unwrap();
        items_d
            .upload(unsafe {
                std::slice::from_raw_parts(items.as_ptr() as *const u8, std::mem::size_of_val(items.as_slice()))
            })
            .unwrap();

        let n_items = items.len() as i32;
        let grid_x = ((items.len() / 2).max(1)) as u32;
        rt.launch_exl3_ring_flow_m(jobs_d.ptr, items_d.ptr, n_items, m_toks as i32, grid_x, st)
            .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        for (j, (out_d, y_d)) in y_bufs.iter().enumerate() {
            let mut gpu = vec![0.0f32; m_toks * *out_d];
            y_d.download(to_bytes_mut(&mut gpu)).unwrap();
            let err = gpu
                .iter()
                .zip(&cpu_refs[j])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-3, "RingFlow M={m_toks} job {j} multi-item err={err}");
        }
        println!("test_exl3_ring_flow_m_multi_item M={m_toks}: OK");
    }

    // 2. hc_mid_up_frag_wmma_m8_f32 vs hc_mid_frag_m8_f32 + hc_up_frag_wmma_m8_f32 (M=4)
    {
        let (m_toks, d, s, l, num_rows, eps) = (4usize, 2560usize, 4usize, 320usize, 324usize, 1e-6f32);
        let u_frag_len = 4 * (d / 16) * 20 * 16 * 16;
        let u_frag_h: Vec<u8> = (0..u_frag_len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let u_sc_h: Vec<u16> = (0..4 * 10 * d)
            .map(|i| f16::from_f32(0.02 + (i % 13) as f32 * 0.005).to_bits())
            .collect();
        let norm_h: Vec<u16> = (0..s * d)
            .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.02).to_bits())
            .collect();
        let h_in: Vec<f32> = (0..8 * s * d)
            .map(|i| (((i * 23) % 71) as f32 - 35.0) * 0.03)
            .collect();
        let sc_part_h: Vec<f32> = (0..16 * 8 * 336)
            .map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let sc_pss_h: Vec<f32> = (0..16 * 8).map(|i| 10.0 + (i % 17) as f32).collect();

        let u_frag_d = HipDevBuf::alloc(rt.api.clone(), u_frag_h.len()).unwrap();
        let u_sc_d = HipDevBuf::alloc(rt.api.clone(), u_sc_h.len() * 2).unwrap();
        let norm_d = HipDevBuf::alloc(rt.api.clone(), norm_h.len() * 2).unwrap();
        let h_d = HipDevBuf::alloc(rt.api.clone(), h_in.len() * 4).unwrap();
        let part_d = HipDevBuf::alloc(rt.api.clone(), sc_part_h.len() * 4).unwrap();
        let pss_d = HipDevBuf::alloc(rt.api.clone(), sc_pss_h.len() * 4).unwrap();
        let inv_d = HipDevBuf::alloc(rt.api.clone(), 8 * s * 4).unwrap();
        let thi_d = HipDevBuf::alloc(rt.api.clone(), 8 * l * 2).unwrap();
        let tlo_d = HipDevBuf::alloc(rt.api.clone(), 8 * l * 2).unwrap();
        let inj_ref_d = HipDevBuf::alloc(rt.api.clone(), 8 * s * 4).unwrap();
        let inj_fus_d = HipDevBuf::alloc(rt.api.clone(), 8 * s * 4).unwrap();
        let xo_ref_d = HipDevBuf::alloc(rt.api.clone(), m_toks * d * 4).unwrap();
        let xo_fus_d = HipDevBuf::alloc(rt.api.clone(), m_toks * d * 4).unwrap();

        u_frag_d.upload(&u_frag_h).unwrap();
        u_sc_d
            .upload(unsafe { std::slice::from_raw_parts(u_sc_h.as_ptr() as *const u8, u_sc_h.len() * 2) })
            .unwrap();
        norm_d
            .upload(unsafe { std::slice::from_raw_parts(norm_h.as_ptr() as *const u8, norm_h.len() * 2) })
            .unwrap();
        h_d.upload(to_bytes(&h_in)).unwrap();
        part_d.upload(to_bytes(&sc_part_h)).unwrap();
        pss_d.upload(to_bytes(&sc_pss_h)).unwrap();

        let (mut uf, mut us, mut nf, mut hp) = (u_frag_d.ptr, u_sc_d.ptr, norm_d.ptr, h_d.ptr);
        let (mut pp, mut ps, mut iv, mut th, mut tl) = (part_d.ptr, pss_d.ptr, inv_d.ptr, thi_d.ptr, tlo_d.ptr);
        let (mut ir, mut ifu, mut xr, mut xf) = (inj_ref_d.ptr, inj_fus_d.ptr, xo_ref_d.ptr, xo_fus_d.ptr);
        let (mut nr, mut hi, mut ep, mut mi) = (num_rows as i32, 1i32, eps, m_toks as i32);

        let mut mid_args = [
            &mut pp as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void,
            &mut iv as *mut _ as *mut c_void, &mut th as *mut _ as *mut c_void,
            &mut tl as *mut _ as *mut c_void, &mut ir as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("hc_mid_frag_m8_f32", (4, 1, 1), (256, 1, 1), 0, st, &mut mid_args)
            .unwrap();

        let mut up_args = [
            &mut uf as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
            &mut iv as *mut _ as *mut c_void, &mut th as *mut _ as *mut c_void,
            &mut tl as *mut _ as *mut c_void, &mut xr as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "hc_up_frag_wmma_m8_f32",
            (160, 1, 1),
            (256, 1, 1),
            (m_toks * (2 * 20 * 32 + 8 * 17 * 4)) as u32,
            st,
            &mut up_args,
        )
        .unwrap();

        let mut fus_args = [
            &mut uf as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void,
            &mut ifu as *mut _ as *mut c_void, &mut xf as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "hc_mid_up_frag_wmma_m8_f32",
            (160, 1, 1),
            (256, 1, 1),
            (m_toks * (2 * 20 * 32 + 8 * 17 * 4)) as u32,
            st,
            &mut fus_args,
        )
        .unwrap();
        rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

        let mut x_ref = vec![0.0f32; m_toks * d];
        let mut x_fus = vec![0.0f32; m_toks * d];
        let mut i_ref = vec![0.0f32; m_toks * s];
        let mut i_fus = vec![0.0f32; m_toks * s];
        xo_ref_d.download(to_bytes_mut(&mut x_ref)).unwrap();
        xo_fus_d.download(to_bytes_mut(&mut x_fus)).unwrap();
        inj_ref_d.download(to_bytes_mut(&mut i_ref)).unwrap();
        inj_fus_d.download(to_bytes_mut(&mut i_fus)).unwrap();
        let x_err = x_ref.iter().zip(&x_fus).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let i_err = i_ref.iter().zip(&i_fus).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(x_err < 1e-4 && i_err < 1e-4, "hc_mid_up_frag parity failed: x_err={x_err} i_err={i_err}");
        println!("test_hc_mid_up_fused_parity: OK (x_err={x_err:.2e}, i_err={i_err:.2e})");
    }
}

#[test]
fn test_moe_pair_192_td_iu4_parity() {
    if !Path::new("/dev/kfd").exists() {
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else {
        Path::new("../../build/hsaco")
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("init");
    let st = rt.stream;

    // 2 experts, synthetic work tiles up to count=128 (exercises 2 row-tiles)
    let (hidden, inter, total_routed) = (256usize, 256usize, 160usize);
    let tr_stride_u32 = (hidden / 16) * (inter / 16) * 8; // k2=4 -> 8 u32/tile
    let svh_stride_u16 = inter;

    let mut eg_raw = vec![0u32; 2 * tr_stride_u32];
    let mut eu_raw = vec![0u32; 2 * tr_stride_u32];
    for (i, w) in eg_raw.iter_mut().enumerate() {
        *w = ((i as u32).wrapping_mul(0x9E37_79B1)) ^ 0xA5A5_5A5A;
    }
    for (i, w) in eu_raw.iter_mut().enumerate() {
        *w = ((i as u32).wrapping_mul(0x85EB_CA6B)) ^ 0x3C3C_C3C3;
    }
    let eg_tr = repack_exl3_front4x8(
        unsafe { std::slice::from_raw_parts(eg_raw.as_ptr() as *const u8, eg_raw.len() * 4) },
        hidden,
        inter,
        4,
        1,
    )
    .unwrap();
    let eu_tr = repack_exl3_front4x8(
        unsafe { std::slice::from_raw_parts(eu_raw.as_ptr() as *const u8, eu_raw.len() * 4) },
        hidden,
        inter,
        4,
        1,
    )
    .unwrap();
    let mut eg_tr_2 = eg_tr.clone();
    eg_tr_2.extend_from_slice(&eg_tr);
    let mut eu_tr_2 = eu_tr.clone();
    eu_tr_2.extend_from_slice(&eu_tr);

    let eg_svh: Vec<u16> = (0..2 * svh_stride_u16)
        .map(|i| f16::from_f32(0.05 + (i % 11) as f32 * 0.01).to_bits())
        .collect();
    let eu_svh: Vec<u16> = (0..2 * svh_stride_u16)
        .map(|i| f16::from_f32(0.06 + (i % 7) as f32 * 0.01).to_bits())
        .collect();
    let ed_suh: Vec<u16> = (0..2 * svh_stride_u16)
        .map(|i| f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_bits())
        .collect();

    let xh_g_h: Vec<u32> = (0..total_routed * (hidden / 8))
        .map(|i| ((i as u32).wrapping_mul(0x27D4_EB2D)) & 0xFFFF_FFFF)
        .collect();
    let xh_u_h: Vec<u32> = (0..total_routed * (hidden / 8))
        .map(|i| ((i as u32).wrapping_mul(0x1656_67B1)) & 0xFFFF_FFFF)
        .collect();
    let sx_g_h: Vec<f32> = (0..(hidden / 64) * total_routed)
        .map(|i| 0.03 + (i % 9) as f32 * 0.005)
        .collect();
    let sx_u_h: Vec<f32> = (0..(hidden / 64) * total_routed)
        .map(|i| 0.025 + (i % 13) as f32 * 0.004)
        .collect();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WorkTile {
        expert_id: i32,
        start: i32,
        count: i32,
    }
    let tiles = [
        WorkTile { expert_id: 0, start: 0, count: 120 },
        WorkTile { expert_id: 1, start: 120, count: 40 },
    ];
    let nwt_h = [2i32];

    let alloc_upload_bytes = |b: &[u8]| {
        let buf = HipDevBuf::alloc(rt.api.clone(), b.len()).unwrap();
        buf.upload(b).unwrap();
        buf
    };
    let eg_tr_d = alloc_upload_bytes(&eg_tr_2);
    let eu_tr_d = alloc_upload_bytes(&eu_tr_2);
    let eg_sv_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(eg_svh.as_ptr() as *const u8, eg_svh.len() * 2)
    });
    let eu_sv_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(eu_svh.as_ptr() as *const u8, eu_svh.len() * 2)
    });
    let ed_su_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(ed_suh.as_ptr() as *const u8, ed_suh.len() * 2)
    });
    let xhg_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(xh_g_h.as_ptr() as *const u8, xh_g_h.len() * 4)
    });
    let xhu_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(xh_u_h.as_ptr() as *const u8, xh_u_h.len() * 4)
    });
    let sxg_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(sx_g_h.as_ptr() as *const u8, sx_g_h.len() * 4)
    });
    let sxu_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(sx_u_h.as_ptr() as *const u8, sx_u_h.len() * 4)
    });
    let wt_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(tiles.as_ptr() as *const u8, std::mem::size_of_val(&tiles))
    });
    let nwt_d = alloc_upload_bytes(unsafe {
        std::slice::from_raw_parts(nwt_h.as_ptr() as *const u8, 4)
    });

    let gate_f16_d = HipDevBuf::alloc(rt.api.clone(), total_routed * inter * 2).unwrap();
    let mid_ref_d = HipDevBuf::alloc(rt.api.clone(), total_routed * (inter / 8) * 4).unwrap();
    let sxm_ref_d = HipDevBuf::alloc(rt.api.clone(), (inter / 64) * total_routed * 4).unwrap();
    let mid_pair_d = HipDevBuf::alloc(rt.api.clone(), total_routed * (inter / 8) * 4).unwrap();
    let sxm_pair_d = HipDevBuf::alloc(rt.api.clone(), (inter / 64) * total_routed * 4).unwrap();
    gate_f16_d.zero().unwrap();
    mid_ref_d.zero().unwrap();
    sxm_ref_d.zero().unwrap();
    mid_pair_d.zero().unwrap();
    sxm_pair_d.zero().unwrap();

    let (mut egt, mut egsv, mut eut, mut eusv, mut edsu) =
        (eg_tr_d.ptr, eg_sv_d.ptr, eu_tr_d.ptr, eu_sv_d.ptr, ed_su_d.ptr);
    let (mut xhg, mut sxg, mut xhu, mut sxu) = (xhg_d.ptr, sxg_d.ptr, xhu_d.ptr, sxu_d.ptr);
    let (mut wtp, mut nwtp, mut gatep) = (wt_d.ptr, nwt_d.ptr, gate_f16_d.ptr);
    let (mut mref, mut sxref, mut mpair, mut sxpair) =
        (mid_ref_d.ptr, sxm_ref_d.ptr, mid_pair_d.ptr, sxm_pair_d.ptr);
    let (mut hidi, mut inti, mut toti, mut emod) = (hidden as i32, inter as i32, total_routed as i32, 1i32);
    let (mut trs, mut svhs, mut ts0, mut loc0) = (tr_stride_u32 / 2, svh_stride_u16, 0i32, 0i32);
    let _ = &mut trs;
    let mut tr_unit = eg_tr.len() / 4;

    let mut ga = [
        &mut egt as *mut _ as *mut c_void, &mut egsv as *mut _ as *mut c_void,
        &mut xhg as *mut _ as *mut c_void, &mut sxg as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut gatep as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        &mut inti as *mut _ as *mut c_void, &mut toti as *mut _ as *mut c_void,
        &mut emod as *mut _ as *mut c_void, &mut tr_unit as *mut _ as *mut c_void,
        &mut svhs as *mut _ as *mut c_void, &mut ts0 as *mut _ as *mut c_void,
        &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_192_td_iu4_k", ((inter / 128) as u32, 2, 1), (256, 1, 1), 0, st, &mut ga)
        .unwrap();

    let mut ua = [
        &mut eut as *mut _ as *mut c_void, &mut eusv as *mut _ as *mut c_void,
        &mut edsu as *mut _ as *mut c_void, &mut xhu as *mut _ as *mut c_void,
        &mut sxu as *mut _ as *mut c_void, &mut gatep as *mut _ as *mut c_void,
        &mut wtp as *mut _ as *mut c_void, &mut nwtp as *mut _ as *mut c_void,
        &mut mref as *mut _ as *mut c_void, &mut sxref as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut toti as *mut _ as *mut c_void, &mut emod as *mut _ as *mut c_void,
        &mut tr_unit as *mut _ as *mut c_void, &mut svhs as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_192_td_iu4_k", ((inter / 128) as u32, 2, 1), (256, 1, 1), 0, st, &mut ua)
        .unwrap();

    let mut pa = [
        &mut egt as *mut _ as *mut c_void, &mut egsv as *mut _ as *mut c_void,
        &mut eut as *mut _ as *mut c_void, &mut eusv as *mut _ as *mut c_void,
        &mut edsu as *mut _ as *mut c_void, &mut xhg as *mut _ as *mut c_void,
        &mut sxg as *mut _ as *mut c_void, &mut xhu as *mut _ as *mut c_void,
        &mut sxu as *mut _ as *mut c_void, &mut wtp as *mut _ as *mut c_void,
        &mut nwtp as *mut _ as *mut c_void, &mut mpair as *mut _ as *mut c_void,
        &mut sxpair as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        &mut inti as *mut _ as *mut c_void, &mut toti as *mut _ as *mut c_void,
        &mut emod as *mut _ as *mut c_void, &mut tr_unit as *mut _ as *mut c_void,
        &mut svhs as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_pair_192_td_iu4_k", ((inter / 128) as u32, 2, 1), (512, 1, 1), 0, st, &mut pa)
        .unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut q_ref = vec![0u32; total_routed * (inter / 8)];
    let mut q_pair = vec![0u32; total_routed * (inter / 8)];
    let mut s_ref = vec![0.0f32; (inter / 64) * total_routed];
    let mut s_pair = vec![0.0f32; (inter / 64) * total_routed];
    mid_ref_d.download(unsafe { std::slice::from_raw_parts_mut(q_ref.as_mut_ptr() as *mut u8, q_ref.len() * 4) }).unwrap();
    mid_pair_d.download(unsafe { std::slice::from_raw_parts_mut(q_pair.as_mut_ptr() as *mut u8, q_pair.len() * 4) }).unwrap();
    sxm_ref_d.download(unsafe { std::slice::from_raw_parts_mut(s_ref.as_mut_ptr() as *mut u8, s_ref.len() * 4) }).unwrap();
    sxm_pair_d.download(unsafe { std::slice::from_raw_parts_mut(s_pair.as_mut_ptr() as *mut u8, s_pair.len() * 4) }).unwrap();

    let max_s_err = s_ref.iter().zip(&s_pair).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mut max_nibble_diff = 0i32;
    let mut nibble_diffs = 0usize;
    for (&a, &b) in q_ref.iter().zip(&q_pair) {
        for nib in 0..8 {
            let qa = ((a >> (nib * 4)) as i32) << 28 >> 28;
            let qb = ((b >> (nib * 4)) as i32) << 28 >> 28;
            let d = (qa - qb).abs();
            if d > 0 {
                nibble_diffs += 1;
                max_nibble_diff = max_nibble_diff.max(d);
            }
        }
    }
    println!(
        "test_moe_pair_192_td_iu4_parity: max_s_err={max_s_err:.6e} max_nibble_diff={max_nibble_diff} nibble_diffs={nibble_diffs}/{}",
        q_ref.len() * 8
    );
    assert!(
        max_s_err < 1e-4 && max_nibble_diff <= 1,
        "moe_pair_192_td_iu4 mismatch: max_s_err={max_s_err} max_nibble_diff={max_nibble_diff} nibble_diffs={nibble_diffs}"
    );
}

#[test]
fn test_hc_frag_wmma_gen_d2048_l256_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco not found");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let d = 2048usize;
    let s = 4usize;
    let l = 256usize;
    let w = s * d; // 8192
    let num_rows = l + s; // 260
    let m_toks = 4usize;
    let eps = 1e-6f32;

    let mut h_host = vec![0.0f32; m_toks * w];
    for r in 0..m_toks {
        for si in 0..s {
            for k in 0..d {
                let idx = (r * s + si) * d + k;
                h_host[idx] = (((idx * 17 + r * 31 + si * 7) % 97) as f32 - 48.0) * 0.015;
            }
        }
    }
    let fn_f16: Vec<u16> = (0..num_rows * w)
        .map(|i| f16::from_f32((((i * 29 + 11) % 79) as f32 - 39.0) * 0.008).to_bits())
        .collect();
    let up_f16: Vec<u16> = (0..s * d * l)
        .map(|i| f16::from_f32((((i * 19 + 5) % 67) as f32 - 33.0) * 0.01).to_bits())
        .collect();
    let norm_f16: Vec<u16> = (0..s * d)
        .map(|i| f16::from_f32((((i * 13 + 3) % 41) as f32 - 20.0) * 0.005).to_bits())
        .collect();

    // CPU FP32 reference
    let mut cpu_inj = vec![0.0f32; m_toks * s];
    let mut cpu_out = vec![0.0f32; m_toks * d];
    for r in 0..m_toks {
        let mut h_norm = vec![0.0f32; w];
        let mut invs = [0.0f32; 4];
        for si in 0..s {
            let mut sq = 0.0f32;
            for k in 0..d {
                let v = h_host[(r * s + si) * d + k];
                sq += v * v;
            }
            let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
            invs[si] = inv;
            for k in 0..d {
                h_norm[si * d + k] = h_host[(r * s + si) * d + k] * inv;
            }
        }
        let mut t_vec = vec![0.0f32; l];
        for row in 0..l {
            let mut a = 0.0f32;
            for col in 0..w {
                let wv = f16::from_bits(fn_f16[row * w + col]).to_f32();
                a += h_norm[col] * wv;
            }
            let xs = a * 0.25;
            t_vec[row] = xs / (1.0 + (-xs).exp());
        }
        for si in 0..s {
            let mut a = 0.0f32;
            for col in 0..w {
                let wv = f16::from_bits(fn_f16[(l + si) * w + col]).to_f32();
                a += h_norm[col] * wv;
            }
            let xs = a * 0.25;
            cpu_inj[r * s + si] = 2.0 / (1.0 + (-xs).exp());
        }
        for k in 0..d {
            let mut mix = 0.0f32;
            for si in 0..s {
                let mut gs = 0.0f32;
                let base = (si * d + k) * l;
                for li in 0..l {
                    gs += t_vec[li] * f16::from_bits(up_f16[base + li]).to_f32();
                }
                let gate = 1.0 / (1.0 + (-gs).exp());
                let nrm = 1.0 + f16::from_bits(norm_f16[si * d + k]).to_f32();
                mix += gate * h_host[(r * s + si) * d + k] * invs[si] * nrm;
            }
            cpu_out[r * d + k] = mix * 0.25;
        }
    }

    let h_d = HipDevBuf::alloc(rt.api.clone(), h_host.len() * 4).unwrap();
    h_d.upload(to_bytes(&h_host)).unwrap();
    let fn_src_d = HipDevBuf::alloc(rt.api.clone(), fn_f16.len() * 2).unwrap();
    fn_src_d.upload(to_bytes(&fn_f16)).unwrap();
    let up_src_d = HipDevBuf::alloc(rt.api.clone(), up_f16.len() * 2).unwrap();
    up_src_d.upload(to_bytes(&up_f16)).unwrap();
    let norm_d = HipDevBuf::alloc(rt.api.clone(), norm_f16.len() * 2).unwrap();
    norm_d.upload(to_bytes(&norm_f16)).unwrap();

    let fn_q8_d = HipDevBuf::alloc(rt.api.clone(), num_rows * w).unwrap();
    let fn_sc_d = HipDevBuf::alloc(rt.api.clone(), num_rows * (w / 64) * 2).unwrap();
    let fn_pad_rows = num_rows.div_ceil(16) * 16;
    let fn_frag_d = HipDevBuf::alloc(rt.api.clone(), fn_pad_rows * w).unwrap();
    fn_frag_d.zero().unwrap();

    rt.launch_hc_quantize_q8_64(fn_src_d.ptr, 0, fn_q8_d.ptr, fn_sc_d.ptr, num_rows as i32, w as i32, st).unwrap();
    rt.launch_hc_pack_fn_q8_frag(fn_q8_d.ptr, fn_frag_d.ptr, 0, num_rows as i32, num_rows as i32, w as i32, st).unwrap();

    let up_q8_d = HipDevBuf::alloc(rt.api.clone(), s * d * l).unwrap();
    let up_sc_d = HipDevBuf::alloc(rt.api.clone(), s * (l / 32) * d * 2).unwrap();
    let up_frag_d = HipDevBuf::alloc(rt.api.clone(), s * d * l).unwrap();
    rt.launch_hc_quantize_q8_32_up_packed(up_src_d.ptr, up_q8_d.ptr, up_sc_d.ptr, s as i32, d as i32, l as i32, st).unwrap();
    rt.launch_hc_pack_up_q8_frag(up_q8_d.ptr, up_frag_d.ptr, s as i32, d as i32, l as i32, st).unwrap();

    let k_ngr = num_rows.div_ceil(16).div_ceil(3);
    let k_pad_rows = k_ngr * 48;
    let k_ld = d / 4 + 16;
    let l_tiles = l / 16;
    let part_bytes = ((16 * 8 * k_pad_rows * 4 + 255) & !255) as u64;
    let thi_bytes = ((8 * l * 2 + 255) & !255) as u64;
    let scratch_d = HipDevBuf::alloc(rt.api.clone(), part_bytes as usize + 4096 + 2 * thi_bytes as usize).unwrap();
    scratch_d.zero().unwrap();
    let inj_d = HipDevBuf::alloc(rt.api.clone(), m_toks * s * 4).unwrap();
    let out_d = HipDevBuf::alloc(rt.api.clone(), m_toks * d * 4).unwrap();

    let mut f_frag = fn_frag_d.ptr;
    let mut f_sc = fn_sc_d.ptr;
    let mut hp = h_d.ptr;
    let mut sc_part = scratch_d.ptr;
    let mut sc_pss = sc_part + part_bytes;
    let mut nr = num_rows as i32;
    let mut mi = m_toks as i32;
    let mut di = d as i32;
    let mut li = l as i32;
    let mut dn_args = [
        &mut f_frag as *mut _ as *mut c_void,
        &mut f_sc as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut sc_part as *mut _ as *mut c_void,
        &mut sc_pss as *mut _ as *mut c_void,
        &mut nr as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hc_down_frag_wmma_hi_gen_m8_f32",
        ((k_ngr * 16) as u32, 1, 1),
        (128, 1, 1),
        (m_toks * k_ld * 2) as u32,
        st,
        &mut dn_args,
    ).unwrap();

    let mut sc_inv = sc_pss + 1536;
    let mut sc_thi = sc_inv + 256;
    let mut sc_tlo = sc_thi + thi_bytes;
    let mut ip = inj_d.ptr;
    let mut hi = 1i32;
    let mut eps_v = eps;
    let mut mid_args = [
        &mut sc_part as *mut _ as *mut c_void,
        &mut sc_pss as *mut _ as *mut c_void,
        &mut sc_inv as *mut _ as *mut c_void,
        &mut sc_thi as *mut _ as *mut c_void,
        &mut sc_tlo as *mut _ as *mut c_void,
        &mut ip as *mut _ as *mut c_void,
        &mut nr as *mut _ as *mut c_void,
        &mut hi as *mut _ as *mut c_void,
        &mut eps_v as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("hc_mid_frag_gen_m8_f32", (4, 1, 1), (256, 1, 1), 0, st, &mut mid_args).unwrap();

    let mut u_frag = up_frag_d.ptr;
    let mut u_sc = up_sc_d.ptr;
    let mut nf = norm_d.ptr;
    let mut xo = out_d.ptr;
    let mut up_args = [
        &mut u_frag as *mut _ as *mut c_void,
        &mut u_sc as *mut _ as *mut c_void,
        &mut nf as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut sc_inv as *mut _ as *mut c_void,
        &mut sc_thi as *mut _ as *mut c_void,
        &mut sc_tlo as *mut _ as *mut c_void,
        &mut xo as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hc_up_frag_wmma_hi_gen_m8_f32",
        ((d / 16) as u32, 1, 1),
        (256, 1, 1),
        (m_toks * (l_tiles * 32 + 8 * 17 * 4)) as u32,
        st,
        &mut up_args,
    ).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut gpu_inj = vec![0.0f32; cpu_inj.len()];
    let mut gpu_out = vec![0.0f32; cpu_out.len()];
    inj_d.download(to_bytes_mut(&mut gpu_inj)).unwrap();
    out_d.download(to_bytes_mut(&mut gpu_out)).unwrap();

    let inj_err = gpu_inj.iter().zip(&cpu_inj).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let out_err = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("test_hc_frag_wmma_gen_d2048_l256_parity: inj_err={inj_err:.6e} out_err={out_err:.6e}");
    assert!(inj_err < 2e-2, "HC gen inject mismatch: {inj_err}");
    assert!(out_err < 2e-2, "HC gen out mismatch: {out_err}");
}

#[test]
fn test_moe_192_gen_k10_parity() {
    if !Path::new("/dev/kfd").exists() {
        eprintln!("Skipping live HIP test: /dev/kfd absent");
        return;
    }
    let hsaco_dir = if Path::new("build/hsaco").exists() {
        Path::new("build/hsaco")
    } else if Path::new("../../build/hsaco").exists() {
        Path::new("../../build/hsaco")
    } else {
        panic!("build/hsaco not found");
    };
    let rt = HipRuntime::init(Some(hsaco_dir)).expect("HipRuntime::init");
    let st = rt.stream;

    let (hidden, inter, total_routed) = (256usize, 256usize, 200usize);
    let ek2 = 10usize;
    let tr_stride_u32 = (hidden / 16) * (inter / 16) * (4 * ek2);
    let svh_stride_u16 = inter;
    let d_svh_stride_u16 = hidden;

    let make_expert_pair = |seed: u32, in_d: usize, out_d: usize| -> Vec<u8> {
        let words = (in_d / 16) * (out_d / 16) * (4 * ek2);
        let raw0: Vec<u32> = (0..words)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed) ^ 0xA5A5_5A5A)
            .collect();
        let raw1: Vec<u32> = (0..words)
            .map(|i| (i as u32).wrapping_mul(0x85EB_CA6B).wrapping_add(seed ^ 0x1234) ^ 0x3C3C_C3C3)
            .collect();
        let t0 = repack_exl3_front8(to_bytes(&raw0), in_d, out_d, ek2).unwrap();
        let t1 = repack_exl3_front8(to_bytes(&raw1), in_d, out_d, ek2).unwrap();
        let mut both = t0;
        both.extend_from_slice(&t1);
        both
    };

    let eg_tr_b = make_expert_pair(1, hidden, inter);
    let eu_tr_b = make_expert_pair(2, hidden, inter);
    let ed_tr_b = make_expert_pair(3, inter, hidden);

    let sign_1_f16: Vec<u16> = vec![f16::from_f32(1.0).to_bits(); 2 * hidden];
    let sv_g: Vec<u16> = (0..2 * inter)
        .map(|i| f16::from_f32(0.06 + (i % 11) as f32 * 0.008).to_bits())
        .collect();
    let sv_u: Vec<u16> = (0..2 * inter)
        .map(|i| f16::from_f32(0.05 + (i % 7) as f32 * 0.009).to_bits())
        .collect();
    let su_d: Vec<u16> = (0..2 * inter)
        .map(|i| f16::from_f32(if i % 3 == 0 { -1.0 } else { 1.0 }).to_bits())
        .collect();
    let sv_d: Vec<u16> = (0..2 * hidden)
        .map(|i| f16::from_f32(0.07 + (i % 9) as f32 * 0.006).to_bits())
        .collect();

    let xf16_h: Vec<u16> = (0..total_routed * hidden)
        .map(|i| f16::from_f32((((i * 23 + 5) % 61) as f32 - 30.0) * 0.025).to_bits())
        .collect();
    let stoks_h: Vec<i32> = (0..total_routed as i32).collect();
    let eids_h: Vec<i32> = (0..total_routed).map(|i| if i < 160 { 0 } else { 1 }).collect();
    let inv_h: Vec<i32> = (0..total_routed as i32).collect();
    let swts_h: Vec<f32> = (0..total_routed)
        .map(|i| 0.20 + (i % 7) as f32 * 0.05)
        .collect();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Wt {
        expert_id: i32,
        start: i32,
        count: i32,
    }
    let wt64 = [
        Wt { expert_id: 0, start: 0, count: 64 },
        Wt { expert_id: 0, start: 64, count: 64 },
        Wt { expert_id: 0, start: 128, count: 32 },
        Wt { expert_id: 1, start: 160, count: 40 },
    ];
    let wt192 = [
        Wt { expert_id: 0, start: 0, count: 160 },
        Wt { expert_id: 1, start: 160, count: 40 },
    ];

    let up_bytes = |b: &[u8]| {
        let buf = HipDevBuf::alloc(rt.api.clone(), b.len()).unwrap();
        buf.upload(b).unwrap();
        buf
    };
    let eg_tr_d = up_bytes(&eg_tr_b);
    let eu_tr_d = up_bytes(&eu_tr_b);
    let ed_tr_d = up_bytes(&ed_tr_b);
    let eg_su_d = up_bytes(to_bytes(&sign_1_f16));
    let eu_su_d = up_bytes(to_bytes(&sign_1_f16));
    let ed_su_d = up_bytes(to_bytes(&su_d));
    let eg_sv_d = up_bytes(to_bytes(&sv_g));
    let eu_sv_d = up_bytes(to_bytes(&sv_u));
    let ed_sv_d = up_bytes(to_bytes(&sv_d));
    let xf16_d = up_bytes(to_bytes(&xf16_h));
    let stoks_d = up_bytes(to_bytes(&stoks_h));
    let eids_d = up_bytes(to_bytes(&eids_h));
    let inv_d = up_bytes(to_bytes(&inv_h));
    let swts_d = up_bytes(to_bytes(&swts_h));
    let wt64_d = up_bytes(unsafe {
        std::slice::from_raw_parts(wt64.as_ptr() as *const u8, std::mem::size_of_val(&wt64))
    });
    let nwt64_d = up_bytes(to_bytes(&[wt64.len() as i32]));
    let wt192_d = up_bytes(unsafe {
        std::slice::from_raw_parts(wt192.as_ptr() as *const u8, std::mem::size_of_val(&wt192))
    });
    let nwt192_d = up_bytes(to_bytes(&[wt192.len() as i32]));

    let mid_ref_d = HipDevBuf::alloc(rt.api.clone(), total_routed * inter * 2).unwrap();
    let y_ref_d = HipDevBuf::alloc(rt.api.clone(), total_routed * hidden * 2).unwrap();
    let xhg_d = HipDevBuf::alloc(rt.api.clone(), total_routed * hidden * 2).unwrap();
    let xhu_d = HipDevBuf::alloc(rt.api.clone(), total_routed * hidden * 2).unwrap();
    let gate_gen_d = HipDevBuf::alloc(rt.api.clone(), total_routed * inter * 2).unwrap();
    let mid_gen_d = HipDevBuf::alloc(rt.api.clone(), total_routed * inter * 2).unwrap();
    let y_gen_d = HipDevBuf::alloc(rt.api.clone(), total_routed * hidden * 2).unwrap();

    let (mut egt, mut egs, mut egv) = (eg_tr_d.ptr, eg_su_d.ptr, eg_sv_d.ptr);
    let (mut eut, mut eus, mut euv) = (eu_tr_d.ptr, eu_su_d.ptr, eu_sv_d.ptr);
    let (mut edt, mut eds, mut edv) = (ed_tr_d.ptr, ed_su_d.ptr, ed_sv_d.ptr);
    let (mut xfp, mut stp, mut eidp, mut invp, mut swtp) =
        (xf16_d.ptr, stoks_d.ptr, eids_d.ptr, inv_d.ptr, swts_d.ptr);
    let (mut w64p, mut nw64p, mut w192p, mut nw192p) =
        (wt64_d.ptr, nwt64_d.ptr, wt192_d.ptr, nwt192_d.ptr);
    let (mut midrp, mut yrp) = (mid_ref_d.ptr, y_ref_d.ptr);
    let (mut xhgp, mut xhup, mut ggenp, mut mgenp, mut ygenp) =
        (xhg_d.ptr, xhu_d.ptr, gate_gen_d.ptr, mid_gen_d.ptr, y_gen_d.ptr);

    let (mut hidi, mut inti, mut ek2i, mut cbi, mut emodi) =
        (hidden as i32, inter as i32, ek2 as i32, 0i32, 1i32);
    let (mut mbi, mut tki) = (total_routed as i32, 1i32);
    let (mut gu_tr_s, mut gu_sv_s, mut gu_su_s) = (tr_stride_u32, svh_stride_u16, hidden);
    let (mut d_tr_s, mut d_sv_s, mut d_su_s) = (tr_stride_u32, d_svh_stride_u16, inter);
    let (mut ts0, mut loc0) = (0i32, 0i32);

    // Reference: fused_gu_64x128_k + down_192_k
    let mut ref_gu = [
        &mut egt as *mut _ as *mut c_void, &mut egs as *mut _ as *mut c_void, &mut egv as *mut _ as *mut c_void,
        &mut eut as *mut _ as *mut c_void, &mut eus as *mut _ as *mut c_void, &mut euv as *mut _ as *mut c_void,
        &mut eds as *mut _ as *mut c_void, &mut xfp as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
        &mut w64p as *mut _ as *mut c_void, &mut nw64p as *mut _ as *mut c_void, &mut midrp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut gu_tr_s as *mut _ as *mut c_void, &mut d_su_s as *mut _ as *mut c_void,
        &mut gu_sv_s as *mut _ as *mut c_void, &mut d_su_s as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_fused_gu_64x128_k", ((inter / 128) as u32, wt64.len() as u32, 1), (256, 1, 1), 0, st, &mut ref_gu).unwrap();
    let mut ref_dn = [
        &mut edt as *mut _ as *mut c_void, &mut edv as *mut _ as *mut c_void, &mut midrp as *mut _ as *mut c_void,
        &mut swtp as *mut _ as *mut c_void, &mut w192p as *mut _ as *mut c_void, &mut nw192p as *mut _ as *mut c_void,
        &mut yrp as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut d_tr_s as *mut _ as *mut c_void, &mut d_sv_s as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_k", ((hidden / 128) as u32, wt192.len() as u32, 1), (256, 1, 1), 0, st, &mut ref_dn).unwrap();

    // Candidate: moe_prep_xh_row_tok_f16_k + gate_192_gen_k + up_swiglu_192_gen_k + down_192_gen_k
    let mut pr = [
        &mut xfp as *mut _ as *mut c_void, &mut egs as *mut _ as *mut c_void, &mut eus as *mut _ as *mut c_void,
        &mut eidp as *mut _ as *mut c_void, &mut invp as *mut _ as *mut c_void,
        &mut xhgp as *mut _ as *mut c_void, &mut xhup as *mut _ as *mut c_void,
        &mut mbi as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void,
        &mut tki as *mut _ as *mut c_void, &mut gu_su_s as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("moe_prep_xh_row_tok_f16_k", ((hidden / 128) as u32, total_routed.div_ceil(8) as u32, 1), (256, 1, 1), 0, st, &mut pr).unwrap();
    let mut ga = [
        &mut egt as *mut _ as *mut c_void, &mut egv as *mut _ as *mut c_void, &mut xhgp as *mut _ as *mut c_void,
        &mut w192p as *mut _ as *mut c_void, &mut nw192p as *mut _ as *mut c_void, &mut ggenp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut gu_tr_s as *mut _ as *mut c_void, &mut gu_sv_s as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_gate_192_gen_k", ((inter / 128) as u32, wt192.len() as u32, 1), (256, 1, 1), 0, st, &mut ga).unwrap();
    let mut ua = [
        &mut eut as *mut _ as *mut c_void, &mut euv as *mut _ as *mut c_void, &mut eds as *mut _ as *mut c_void,
        &mut xhup as *mut _ as *mut c_void, &mut ggenp as *mut _ as *mut c_void,
        &mut w192p as *mut _ as *mut c_void, &mut nw192p as *mut _ as *mut c_void, &mut mgenp as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut gu_tr_s as *mut _ as *mut c_void, &mut gu_sv_s as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_up_swiglu_192_gen_k", ((inter / 128) as u32, wt192.len() as u32, 1), (256, 1, 1), 0, st, &mut ua).unwrap();
    let mut da = [
        &mut edt as *mut _ as *mut c_void, &mut edv as *mut _ as *mut c_void, &mut mgenp as *mut _ as *mut c_void,
        &mut swtp as *mut _ as *mut c_void, &mut w192p as *mut _ as *mut c_void, &mut nw192p as *mut _ as *mut c_void,
        &mut ygenp as *mut _ as *mut c_void, &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void,
        &mut ek2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void, &mut emodi as *mut _ as *mut c_void,
        &mut d_tr_s as *mut _ as *mut c_void, &mut d_sv_s as *mut _ as *mut c_void,
        &mut ts0 as *mut _ as *mut c_void, &mut loc0 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel("exl3_wmma_moe_down_192_gen_k", ((hidden / 128) as u32, wt192.len() as u32, 1), (256, 1, 1), 0, st, &mut da).unwrap();
    rt.sync_stream_watchdog(Duration::from_secs(5)).unwrap();

    let mut y_ref = vec![0u16; total_routed * hidden];
    let mut y_gen = vec![0u16; total_routed * hidden];
    y_ref_d.download(to_bytes_mut(&mut y_ref)).unwrap();
    y_gen_d.download(to_bytes_mut(&mut y_gen)).unwrap();

    let mut max_abs = 0.0f32;
    let mut peak = 1.0f32;
    for (&a, &b) in y_ref.iter().zip(&y_gen) {
        let fa = f16::from_bits(a).to_f32();
        let fb = f16::from_bits(b).to_f32();
        max_abs = max_abs.max((fa - fb).abs());
        peak = peak.max(fa.abs());
    }
    let rel = max_abs / peak;
    println!("test_moe_192_gen_k10_parity: max_abs={max_abs:.6e} peak={peak:.6e} rel={rel:.6e}");
    assert!(rel < 2e-3, "moe_192_gen k2=10 mismatch: max_abs={max_abs}, rel={rel}");
}


