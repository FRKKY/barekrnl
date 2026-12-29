//! Real HTTP requests, the real tokenizer and the real scheduler over a model
//! that recites a fixed reply. Needs the model's first GGUF shard, no GPU:
//! `BAREKRNL_TEST_GGUF=... cargo test -p barekrnl-serve -- --ignored`

use std::process::Command;
use std::sync::Arc;
use std::sync::mpsc::channel;

use barekrnl_decode::{GrammarSession, SamplingParams};
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use barekrnl_serve::constraint::Constraints;
use barekrnl_serve::http::{App, router};
use barekrnl_serve::schedule::{Lane, Model, Result, Scheduler};
use serde_json::{Value, json};

/// Recites `reply`, two tokens a step.
struct Reciter {
    reply: Vec<u32>,
    stop: u32,
}

impl Model for Reciter {
    type Session = ();
    type Saved = ();
    fn save(&mut self, (): &()) -> Result<()> {
        Ok(())
    }
    fn load(&mut self, (): &mut (), (): &()) -> Result<()> {
        Ok(())
    }
    fn saved_bytes((): &()) -> usize {
        0
    }
    fn context(&self) -> usize {
        4096
    }
    fn is_stop(&self, token: u32) -> bool {
        token == self.stop
    }
    fn new_session(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset(&mut self, (): &mut ()) -> Result<()> {
        Ok(())
    }
    fn read(&mut self, (): &mut (), _: &[u32], _: bool, _: usize) -> Result<bool> {
        Ok(true)
    }
    fn resume(&mut self, (): &mut ()) -> Result<bool> {
        Ok(true)
    }
    fn first(
        &mut self,
        (): &mut (),
        _: &SamplingParams,
        _: Option<&mut GrammarSession>,
    ) -> Result<u32> {
        Ok(self.reply[0])
    }
    fn write(&mut self, lanes: &mut [Lane<'_, ()>]) -> Result<Vec<Result<Vec<u32>>>> {
        let rest = |lane: &Lane<'_, ()>| {
            Ok(self.reply[lane.wrote..].iter().copied().take(lane.most.min(2)).collect())
        };
        Ok(lanes.iter().map(rest).collect())
    }
}

fn post(base: &str, body: &Value) -> (String, String) {
    let out = Command::new("curl")
        .args(["-sS", "--max-time", "20", "-w", "\n%{http_code}", "-d", &body.to_string()])
        .args(["-H", "Content-Type: application/json", &format!("{base}/v1/chat/completions")])
        .output()
        .expect("curl runs");
    let text = String::from_utf8(out.stdout).expect("UTF-8");
    let (body, code) = text.rsplit_once('\n').expect("a status line");
    (code.to_owned(), body.to_owned())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs BAREKRNL_TEST_GGUF"]
async fn chat_over_http() {
    let path = std::env::var_os("BAREKRNL_TEST_GGUF").unwrap();
    let tokenizer = Arc::new(Tokenizer::from_gguf_path(path.as_ref()).unwrap());
    let written = "[THINK]hm[/THINK]안녕하세요[TOOL_CALLS]read[ARGS]{\"path\": \"a\"}</s>";
    let reply = tokenizer.encode(written.as_bytes(), true);
    let (total, stop) = (reply.len() as u64, tokenizer.eos_id().unwrap());
    assert_eq!(reply.last(), Some(&stop));
    let mut scheduler = Scheduler::new(Reciter { reply, stop }, 2, 0).unwrap();
    let (requests, queue) = channel();
    std::thread::spawn(move || scheduler.run(&queue));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let constraints = Constraints::new(&tokenizer).unwrap();
    let app = App { name: "m".into(), context: 4096, tokenizer, constraints, requests };
    tokio::spawn(async move { axum::serve(listener, router(app)).await });

    let ask = json!({ "messages": [{ "role": "user", "content": "hi" }], "temperature": 0 });
    let with = |more: Value| {
        let mut body = ask.clone();
        for (key, value) in more.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };

    let (code, body) = post(&base, &ask);
    assert_eq!(code, "200", "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let choice = &v["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "hm");
    assert_eq!(choice["message"]["content"], "안녕하세요");
    let function = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(*function, json!({ "name": "read", "arguments": "{\"path\": \"a\"}" }));
    // The stop token is not counted.
    assert_eq!(v["usage"]["completion_tokens"], total - 1);

    let stream = json!({ "stream": true, "stream_options": { "include_usage": true } });
    let (code, body) = post(&base, &with(stream));
    assert_eq!(code, "200");
    let data: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.last(), Some(&"[DONE]"));
    let chunks: Vec<Value> =
        data[..data.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    let text: String =
        chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "안녕하세요");
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], total - 1);

    let (_, body) = post(&base, &with(json!({ "max_tokens": 1 })));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 1);

    // A stop string ends the answer before it, and with it the reply.
    let (_, body) = post(&base, &with(json!({ "stop": "하세" })));
    let v: Value = serde_json::from_str(&body).unwrap();
    let choice = &v["choices"][0];
    assert_eq!(
        (&choice["message"]["content"], &choice["finish_reason"]),
        (&json!("안녕"), &json!("stop"))
    );
    assert!(choice["message"]["tool_calls"].is_null());
    let (_, body) = post(&base, &with(json!({ "stop": ["하세"], "stream": true })));
    assert!(body.trim_end().ends_with("data: [DONE]") && !body.contains("tool_calls"), "{body}");

    for refused in [
        json!({ "stop": [""] }),
        json!({ "logprobs": true }),
        json!({ "response_format": { "type": "xml" } }),
        json!({ "tool_choice": "required" }),
        json!({ "temperature": 9 }),
        json!({ "max_tokens": 0 }),
        json!({ "messages": [] }),
        json!({ "messages": [{ "role": "user", "content": "a ".repeat(5000) }] }),
    ] {
        let (code, body) = post(&base, &with(refused.clone()));
        assert_eq!(code, "400", "{refused} gave {body}");
    }
}
