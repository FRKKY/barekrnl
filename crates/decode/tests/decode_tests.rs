use barekrnl_core::synthetic::SyntheticModel;
use barekrnl_core::traits::{Drafter, ExecCtx, HiddenTapBuffer, HiddenTapSpec};
use barekrnl_decode::spec::drafters::{
    DFlashDrafter, DmtpDrafter, Eagle3Drafter, MtpDrafter, NgramDrafter, SmallDraftDrafter,
};
use barekrnl_decode::{
    AdaptiveSpecController, ChatMessage, ChatTemplateEngine, GrammarEngine, SamplingParams,
    StreamDelta, StreamingOutputParser, Tokenizer, canonical_sample, leviathan_verify_proposal,
};
use std::collections::HashMap;
use std::sync::Arc;

fn dummy_ctx() -> ExecCtx {
    ExecCtx {
        stream_handle: 0,
        strict_determinism: true,
        batch_tokens: 1,
        seq_len_hint: 8,
    }
}

#[test]
fn test_all_seven_drafters_and_lossless_leviathan_temp_zero_and_positive() {
    let target = Arc::new(SyntheticModel::build("Qwen3ForCausalLM", 64, 32, 4, None));
    let draft_m = Arc::new(SyntheticModel::build("Qwen3ForCausalLM", 64, 32, 2, None));
    let mut state = target.new_state();
    let (_l0, taps0) = target.forward_token(5, 0, &mut state);

    let mut tap_buf = HiddenTapBuffer {
        layers: HashMap::new(),
        hidden_dim: 32,
        dev_ptrs: HashMap::new(),
    };
    for (i, t) in taps0.iter().enumerate() {
        tap_buf.layers.insert(i, t.clone());
    }

    let mut drafters: Vec<Box<dyn Drafter>> = vec![
        Box::new(NgramDrafter::new(2)),
        Box::new(SmallDraftDrafter::new(draft_m)),
        Box::new(MtpDrafter::new(32, 64, 4)),
        Box::new(DFlashDrafter::new(false, vec![0, 2], 32, 64)),
        Box::new(DFlashDrafter::new(true, vec![0, 2], 32, 64)),
        Box::new(DmtpDrafter {
            mtp: MtpDrafter::new(32, 64, 2),
            dflash2: DFlashDrafter::new(true, vec![0, 2], 32, 64),
        }),
        Box::new(Eagle3Drafter::new(vec![0, 2, 3], 32, 64, 2)),
    ];

    let ctx = dummy_ctx();
    for d in &mut drafters {
        let _: HiddenTapSpec = d.tap_spec();
        let prop = d.propose(&ctx, &[1, 5], &tap_buf, 4, None).unwrap();
        assert!(!prop.tokens.is_empty(), "drafter {} produced empty proposal", d.kind());

        // Evaluate target over proposal on cloned state and verify greedy parity
        let mut st_spec = state.snapshot();
        let mut target_rows = Vec::new();
        let mut prev = 5u32;
        for (idx, &dtok) in prop.tokens.iter().enumerate() {
            let (logits, _) = target.forward_token(prev, 1 + idx, &mut st_spec);
            target_rows.push(logits);
            prev = dtok;
        }
        let (final_l, _) = target.forward_token(prev, 1 + prop.tokens.len(), &mut st_spec);
        target_rows.push(final_l);

        let accepted_greedy =
            leviathan_verify_proposal(&prop, &target_rows, 0.0, 42, 1, None).unwrap();
        // First emitted token in greedy MUST equal argmax(target_rows[0])
        let expected_first = canonical_sample(&target_rows[0], &[], &SamplingParams::default(), None, 0, 0).token_id;
        let actual_first = accepted_greedy
            .accepted_tokens
            .first()
            .copied()
            .unwrap_or(accepted_greedy.bonus_token);
        assert_eq!(actual_first, expected_first, "greedy mismatch for drafter {}", d.kind());

        // Also test stochastic Leviathan verification (temp=0.8) runs cleanly
        let accepted_stoch =
            leviathan_verify_proposal(&prop, &target_rows, 0.8, 123, 7, None).unwrap();
        assert!(accepted_stoch.accepted_tokens.len() <= prop.tokens.len());
        d.on_verify_result(&ctx, &accepted_greedy, &tap_buf).unwrap();
    }
}

#[test]
fn test_stochastic_leviathan_chi_squared_lossless() {
    // 4-token vocab: compare direct target sampling vs speculative Leviathan sampling over 6,000 draws
    let logits = vec![2.0f32, 1.2, 0.5, -0.4];
    let target_probs = barekrnl_core::cpu_oracle::softmax_f32(&logits);
    // Intentionally biased draft distribution q(x)
    let q_probs = vec![0.10f32, 0.60, 0.20, 0.10];

    let mut counts = [0usize; 4];
    let n_trials = 6000usize;
    let rows = vec![logits.clone(), logits.clone()];
    for s in 0..n_trials {
        // Draw draft token from q_probs deterministically via Philox
        let rng = barekrnl_decode::philox4x32_10([s as u32, 99, 0, 0], [7, 13]);
        let u = ((rng[0] >> 8) as f32) / 16_777_216.0;
        let mut cdf = 0.0;
        let mut d_tok = 3u32;
        for (i, &q) in q_probs.iter().enumerate() {
            cdf += q;
            if u <= cdf {
                d_tok = i as u32;
                break;
            }
        }
        let prop = barekrnl_core::traits::DraftProposal {
            kind: barekrnl_core::traits::ProposalKind::CausalLinear,
            anchor_token: 0,
            tokens: vec![d_tok],
            parent_idx: vec![-1],
            draft_probs: q_probs.clone(),
            draft_logprobs: Vec::new(),
        };
        let acc = leviathan_verify_proposal(&prop, &rows, 1.0, 999, s as u64, None).unwrap();
        let emitted = acc.accepted_tokens.first().copied().unwrap_or(acc.bonus_token);
        counts[emitted as usize] += 1;
    }
    let mut chi2 = 0.0f64;
    for i in 0..4 {
        let exp = target_probs[i] as f64 * (n_trials as f64);
        let diff = (counts[i] as f64) - exp;
        chi2 += (diff * diff) / exp;
    }
    // df=3 critical value at p=0.001 is 16.27; well within lossless target distribution
    println!("Leviathan stochastic chi2={chi2:.3} (counts={counts:?})");
    assert!(chi2 < 12.0, "chi-squared divergence too high: {chi2}");
}

#[test]
fn test_adaptive_controller_and_grammar_rollback_and_utf8_streaming() {
    let mut ctrl = AdaptiveSpecController::new(8);
    for _ in 0..10 {
        ctrl.observe(16, 0, 8);
    }
    assert_eq!(ctrl.recommended_draft_len(16), 0);

    // llguidance JSON schema + rollback
    let ge = GrammarEngine::from_single_byte().unwrap();
    let mut sess = ge
        .compile_json_schema(serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        }))
        .unwrap();
    let mask0 = sess.next_mask().unwrap();
    assert!(mask0.is_allowed(b'{' as usize));
    assert!(!mask0.is_allowed(b'a' as usize));
    sess.commit_token(b'{' as u32).unwrap();
    sess.rollback(1).unwrap();
    let mask_after_rb = sess.next_mask().unwrap();
    assert!(mask_after_rb.is_allowed(b'{' as usize));

    // Jinja2 template render
    let tmpl = ChatTemplateEngine::from_raw(
        Some("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"),
        "<bos>".into(),
        "<eos>".into(),
    )
    .unwrap();
    let rendered = tmpl
        .render(
            &[ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            None,
            true,
            true,
        )
        .unwrap();
    assert_eq!(rendered, "<|user|>hi<|assistant|>");

    // Multi-byte Korean Hangul UTF-8 + <think> + stop-string + tool_call streaming parser
    let mut sp = StreamingOutputParser::new(vec!["\nUser:".into()], false);
    let mut all = Vec::new();
    let hangul = "안녕".as_bytes(); // 6 bytes; split right inside first 3-byte char!
    all.extend(sp.push_bytes(b"<think>plan</think>"));
    all.extend(sp.push_bytes(&hangul[..2]));
    all.extend(sp.push_bytes(&hangul[2..]));
    all.extend(sp.push_bytes(b"<tool_call>{\"name\":\"get_px\",\"arguments\":{\"t\":\"069500\"}}</tool_call>\nUser: ignored"));
    all.extend(sp.finish());

    assert!(all.contains(&StreamDelta::Thinking("plan".into())));
    assert!(all.iter().any(|d| matches!(d, StreamDelta::Text(s) if s.contains("안녕"))));
    assert!(all.iter().any(|d| matches!(d, StreamDelta::ToolCallStart { name, .. } if name == "get_px")));
    assert!(all.contains(&StreamDelta::Stopped));

    let tok = Tokenizer::from_synthetic_vocab(300);
    assert_eq!(tok.vocab_size(), 300);
}

#[test]
fn test_qwen4_chat_template_on_model_dir_if_present() {
    let Ok(dir_str) = std::env::var("BAREKRNL_TEST_MODEL_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir_str);
    if !dir.join("tokenizer_config.json").exists() {
        return;
    }
    let eng = ChatTemplateEngine::from_model_dir(dir).expect("load model template");
    let msgs = [ChatMessage {
        role: "user".into(),
        content: Some("Hello".into()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        reasoning_content: None,
    }];
    let out_nothink = eng.render(&msgs, None, true, false).expect("render no_think");
    let out_think = eng.render(&msgs, None, true, true).expect("render think");
    assert!(out_nothink.contains("<|im_start|>assistant"), "{out_nothink}");
    assert!(out_think.contains("<|im_start|>assistant"), "{out_think}");
}

#[test]
fn test_stream_parser_start_in_thinking_and_qwen_xml_tool_calls() {
    let mut sp = StreamingOutputParser::new(vec![], true);
    let mut deltas = Vec::new();
    deltas.extend(sp.push_bytes(b"step one\nstep two</think>\n\nFinal "));
    deltas.extend(sp.push_bytes(
        b"<tool_call>\n<function=get_price>\n<parameter=ticker>\n005930\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>",
    ));
    deltas.extend(sp.push_bytes(
        b"<tool_call>{\"name\":\"get_vol\",\"arguments\":{\"ticker\":\"069500\"}}</tool_call>",
    ));
    deltas.extend(sp.finish());

    assert!(deltas.iter().any(|d| matches!(d, StreamDelta::Thinking(s) if s.contains("step one"))));
    assert!(deltas.iter().any(|d| matches!(d, StreamDelta::Text(s) if s.contains("Final"))));
    assert!(deltas.contains(&StreamDelta::ToolCallStart {
        id: "call_0".into(),
        name: "get_price".into(),
    }));
    let xml_args: serde_json::Value = deltas
        .iter()
        .find_map(|d| match d {
            StreamDelta::ToolCallArgsDelta { index: 0, partial_json } => {
                serde_json::from_str(partial_json).ok()
            }
            _ => None,
        })
        .expect("call_0 json args");
    assert_eq!(xml_args["ticker"], serde_json::json!("005930"));
    assert_eq!(xml_args["limit"], serde_json::json!(10));
    assert!(deltas.contains(&StreamDelta::ToolCallStart {
        id: "call_1".into(),
        name: "get_vol".into(),
    }));
    assert!(deltas.contains(&StreamDelta::ToolCallEnd { index: 0 }));
    assert!(deltas.contains(&StreamDelta::ToolCallEnd { index: 1 }));
}

#[test]
fn test_gpt2_dir_tokenizer_roundtrip() {
    let dir = std::env::temp_dir().join(format!("barekrnl_gpt2_tok_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("vocab.json"),
        r#"{"a":0,"b":1,"c":2,"ab":3,"Ġ":4,"<|im_start|>":5,"<|im_end|>":6}"#,
    )
    .unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\na b\n").unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":"gpt2","vocab_size":7,"special_ids":{"tokenizer.ggml.eos_token_id":6,"tokenizer.ggml.bos_token_id":5}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("token_type.json"), r#"[1,1,1,1,1,3,3]"#).unwrap();

    let tok = Tokenizer::from_gpt2_dir(&dir).expect("from_gpt2_dir");
    assert_eq!(tok.vocab_size(), 7);
    assert_eq!(tok.bos_id, Some(5));
    assert!(tok.eos_ids.contains(&6));
    let ids = tok.encode("<|im_start|>abc<|im_end|>", false);
    assert_eq!(ids, vec![5, 3, 2, 6]);
    assert_eq!(tok.decode(&ids), "<|im_start|>abc<|im_end|>");
    let _ = std::fs::remove_dir_all(&dir);
}
