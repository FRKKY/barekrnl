use barekrnl::engine::InferenceEngine;
use barekrnl::scheduler::BatchScheduler;
use barekrnl::server::{AppState, build_router};
use barekrnl_core::mem::uma::ScratchArena;
use barekrnl_core::synthetic::SyntheticModel;
use barekrnl_core::traits::KvDTypePolicy;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_THIS_THREAD.try_with(|c| {
            if c.get() {
                ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn test_zero_hot_path_heap_allocs_with_scratch_arena() {
    let mut arena = ScratchArena::new(1024 * 1024).unwrap();
    let w = vec![0.25f32; 256 * 256];

    // Touch TLS before enabling counting so TLS init itself isn't counted
    TRACK_THIS_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|c| c.set(true));

    for _ in 0..20 {
        arena.reset();
        let x = arena.alloc_f32(256).unwrap();
        x.fill(0.5);
        let x_ptr = x.as_ptr();
        let out = arena.alloc_f32(256).unwrap();
        for r in 0..256 {
            let mut acc = 0.0f32;
            for c in 0..256 {
                acc += w[r * 256 + c] * unsafe { *x_ptr.add(c) };
            }
            out[r] = acc;
        }
    }

    TRACK_THIS_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(allocs, 0, "Expected 0 hot-path heap allocs, got {allocs}");
}

#[tokio::test]
async fn test_openai_and_anthropic_http_endpoints_and_hotswap() {
    let dir = std::env::temp_dir().join("barekrnl_srv_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let model = SyntheticModel::build("Qwen3ForCausalLM", 64, 32, 2, None);
    let gguf_path = dir.join("tiny.gguf");
    model.export_tiny_gguf(&gguf_path).unwrap();

    // Also add missing layer tensors into GGUF? export_tiny_gguf writes embed/lm_head/q0.
    // Let's write a full 1-layer tiny GGUF for full end-to-end HTTP test:
    write_full_tiny_gguf(&dir.join("full_tiny.gguf"), &model);

    let eng = InferenceEngine::load(&dir.join("full_tiny.gguf"), Some("tiny-qwen".into()), false, KvDTypePolicy::StrictBF16, true).unwrap();
    let sched = BatchScheduler::new(eng, 4, 512);
    let app = build_router(AppState {
        sched,
        api_key: None,
        allow_hotswap: true,
        spec_kind: Some("ngram".into()),
    });

    // 1. /health & /v1/models
    let resp = tower_oneshot(
        app.clone(),
        Request::builder().uri("/health").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. OpenAI /v1/chat/completions
    let oai_body = serde_json::json!({
        "model": "tiny-qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp_oai = tower_oneshot(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(oai_body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(resp_oai.status(), StatusCode::OK);

    // 3. Anthropic /v1/messages
    let ant_body = serde_json::json!({
        "model": "tiny-qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let resp_ant = tower_oneshot(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(Body::from(ant_body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(resp_ant.status(), StatusCode::OK);

    // 4. POST /admin/load hot-swap
    let hs_body = serde_json::json!({
        "model_path": dir.join("full_tiny.gguf").to_string_lossy(),
        "model_id": "tiny-qwen-v2",
        "use_hip": false
    });
    let resp_hs = tower_oneshot(
        app,
        Request::builder()
            .method("POST")
            .uri("/admin/load")
            .header("content-type", "application/json")
            .body(Body::from(hs_body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(resp_hs.status(), StatusCode::OK);

    let _ = std::fs::remove_dir_all(&dir);
}

async fn tower_oneshot(app: axum::Router, req: Request<Body>) -> axum::response::Response {
    // Use axum's into_service via tokio listener on port 0 for 100% real TCP/HTTP integration!
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let method = req.method().as_str().to_string();
    let uri = req.uri().to_string();
    let has_ct = req.headers().contains_key("content-type");
    let body_bytes = axum::body::to_bytes(req.into_body(), 1024 * 1024).await.unwrap();
    let mut raw = format!("{method} {uri} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {}\r\n", body_bytes.len());
    if has_ct {
        raw.push_str("Content-Type: application/json\r\n");
    }
    raw.push_str("\r\n");
    stream.write_all(raw.as_bytes()).await.unwrap();
    stream.write_all(&body_bytes).await.unwrap();
    let mut resp_bytes = Vec::new();
    let _ = stream.read_to_end(&mut resp_bytes).await;
    srv.abort();
    let text = String::from_utf8_lossy(&resp_bytes);
    let status_code = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let body_part = text.split("\r\n\r\n").nth(1).unwrap_or("");
    axum::response::Response::builder()
        .status(StatusCode::from_u16(status_code).unwrap())
        .body(Body::from(body_part.to_string()))
        .unwrap()
}

fn write_full_tiny_gguf(path: &std::path::Path, m: &SyntheticModel) {
    use barekrnl_core::formats::gguf::{GgmlType, GgufValue, write_gguf_v3};
    let cfg = &m.plan.config;
    let toks: Vec<GgufValue> = (0..cfg.vocab_size).map(|i| GgufValue::Str(format!("t{i}"))).collect();
    let meta = vec![
        ("general.architecture", GgufValue::Str("qwen3".into())),
        ("qwen3.embedding_length", GgufValue::U32(cfg.hidden_size as u32)),
        ("qwen3.block_count", GgufValue::U32(cfg.num_hidden_layers as u32)),
        ("qwen3.attention.head_count", GgufValue::U32(cfg.num_attention_heads as u32)),
        ("qwen3.attention.head_count_kv", GgufValue::U32(cfg.num_key_value_heads as u32)),
        ("qwen3.attention.key_length", GgufValue::U32(cfg.head_dim as u32)),
        ("qwen3.feed_forward_length", GgufValue::U32(cfg.intermediate_size as u32)),
        ("tokenizer.ggml.tokens", GgufValue::Array(toks)),
    ];
    let to_b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut blobs: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("token_embd.weight".into(), vec![cfg.hidden_size, cfg.vocab_size], to_b(&m.embed)),
        ("output.weight".into(), vec![cfg.hidden_size, cfg.vocab_size], to_b(&m.lm_head)),
        ("output_norm.weight".into(), vec![cfg.hidden_size], to_b(&m.final_norm)),
    ];
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (l, lw) in m.layers.iter().enumerate() {
        blobs.push((format!("blk.{l}.attn_norm.weight"), vec![cfg.hidden_size], to_b(&lw.norm1)));
        blobs.push((format!("blk.{l}.ffn_norm.weight"), vec![cfg.hidden_size], to_b(&lw.norm2)));
        blobs.push((format!("blk.{l}.attn_q.weight"), vec![cfg.hidden_size, q_dim], to_b(&lw.wq)));
        blobs.push((format!("blk.{l}.attn_k.weight"), vec![cfg.hidden_size, kv_dim], to_b(&lw.wk)));
        blobs.push((format!("blk.{l}.attn_v.weight"), vec![cfg.hidden_size, kv_dim], to_b(&lw.wv)));
        blobs.push((format!("blk.{l}.attn_output.weight"), vec![q_dim, cfg.hidden_size], to_b(&lw.wo)));
        blobs.push((format!("blk.{l}.attn_q_norm.weight"), vec![cfg.head_dim], to_b(&lw.q_norm)));
        blobs.push((format!("blk.{l}.attn_k_norm.weight"), vec![cfg.head_dim], to_b(&lw.k_norm)));
        blobs.push((format!("blk.{l}.ffn_gate.weight"), vec![cfg.hidden_size, cfg.intermediate_size], to_b(&lw.gate)));
        blobs.push((format!("blk.{l}.ffn_up.weight"), vec![cfg.hidden_size, cfg.intermediate_size], to_b(&lw.up)));
        blobs.push((format!("blk.{l}.ffn_down.weight"), vec![cfg.intermediate_size, cfg.hidden_size], to_b(&lw.down)));
    }
    let refs: Vec<(&str, &[usize], GgmlType, &[u8])> = blobs
        .iter()
        .map(|(n, d, b)| (n.as_str(), d.as_slice(), GgmlType::F32, b.as_slice()))
        .collect();
    write_gguf_v3(path, &meta, &refs).unwrap();
}
