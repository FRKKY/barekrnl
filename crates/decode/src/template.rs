use minijinja::{Environment, Value};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

pub struct ChatTemplateEngine {
    env: Environment<'static>,
    has_template: bool,
    is_qwen4: bool,
    pub bos_token: String,
    pub eos_token: String,
}

impl ChatTemplateEngine {
    pub fn from_model_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("tokenizer_config.json");
        let jinja_path = dir.join("chat_template.jinja");
        let is_qwen4 = dir.join("encoding_qwen4.py").is_file()
            || std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .is_some_and(|s| s.contains("\"qwen4"));
        let mut tmpl_src: Option<String> = None;
        let mut bos = String::new();
        let mut eos = "<|im_end|>".to_string();

        if cfg_path.exists() {
            let raw = std::fs::read_to_string(&cfg_path).map_err(|e| e.to_string())?;
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(s) = v.get("chat_template").and_then(|x| x.as_str()) {
                    tmpl_src = Some(s.to_string());
                } else if let Some(arr) = v.get("chat_template").and_then(|x| x.as_array())
                    && let Some(first) = arr.first().and_then(|o| o.get("template")).and_then(|x| x.as_str())
                {
                    tmpl_src = Some(first.to_string());
                }
                if let Some(b) = extract_token_str(v.get("bos_token")) {
                    bos = b;
                }
                if let Some(e) = extract_token_str(v.get("eos_token")) {
                    eos = e;
                }
            }
        }
        if tmpl_src.is_none() && jinja_path.exists() {
            tmpl_src = std::fs::read_to_string(&jinja_path).ok();
        }
        Ok(Self::from_raw(tmpl_src.as_deref(), bos, eos)?.with_qwen4(is_qwen4))
    }

    pub fn with_qwen4(mut self, qwen4: bool) -> Self {
        self.is_qwen4 = qwen4;
        self
    }

    pub fn from_raw(template_src: Option<&str>, bos_token: String, eos_token: String) -> Result<Self, String> {
        let mut env = Environment::new();
        // Add HF Jinja2 helper filter `tojson`, function `raise_exception`, and Python string methods.
        env.add_filter("tojson", |v: Value| -> Result<String, minijinja::Error> {
            serde_json::to_string(&v)
                .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
        });
        env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        });
        env.set_unknown_method_callback(|_state, value, method, args| {
            if let Some(s) = value.as_str() {
                match method {
                    "startswith" => {
                        let (pat,): (String,) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.starts_with(&pat)));
                    }
                    "endswith" => {
                        let (pat,): (String,) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.ends_with(&pat)));
                    }
                    "strip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_matches(|ch| c.contains(ch)),
                            None => s.trim(),
                        };
                        return Ok(Value::from(res));
                    }
                    "lstrip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_start_matches(|ch| c.contains(ch)),
                            None => s.trim_start(),
                        };
                        return Ok(Value::from(res));
                    }
                    "rstrip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_end_matches(|ch| c.contains(ch)),
                            None => s.trim_end(),
                        };
                        return Ok(Value::from(res));
                    }
                    "lower" => {
                        let (): () = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.to_lowercase()));
                    }
                    "upper" => {
                        let (): () = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.to_uppercase()));
                    }
                    "split" => {
                        let (sep,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let parts: Vec<String> = match sep {
                            Some(ref p) => s.split(p.as_str()).map(str::to_string).collect(),
                            None => s.split_whitespace().map(str::to_string).collect(),
                        };
                        return Ok(Value::from(parts));
                    }
                    "replace" => {
                        let (old, new): (String, String) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.replace(&old, &new)));
                    }
                    _ => {}
                }
            }
            Err(minijinja::Error::new(
                minijinja::ErrorKind::UnknownMethod,
                format!("unknown method {method}"),
            ))
        });
        let has_template = if let Some(src) = template_src {
            env.add_template_owned("chat".to_string(), src.to_string())
                .map_err(|e| format!("compile chat_template jinja: {e}"))?;
            true
        } else {
            false
        };
        Ok(Self {
            env,
            has_template,
            is_qwen4: false,
            bos_token,
            eos_token,
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, String> {
        if !self.has_template {
            // Clean ChatML fallback when no template file exists
            let mut out = String::new();
            for m in messages {
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                if let Some(c) = &m.content {
                    out.push_str(c);
                }
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                if self.is_qwen4 {
                    out.push_str("<|im_start|>assistant\n<think>");
                    if !enable_thinking {
                        out.push_str("</think>");
                    }
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    if !enable_thinking {
                        out.push_str("<think>\n\n</think>\n\n");
                    }
                }
            }
            return Ok(out);
        }

        let tmpl = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = minijinja::context! {
            messages => Value::from_serialize(messages),
            tools => tools.map(Value::from_serialize),
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            bos_token => &self.bos_token,
            eos_token => &self.eos_token,
        };
        tmpl.render(ctx).map_err(|e| format!("render chat template: {e}"))
    }
}

fn extract_token_str(v: Option<&serde_json::Value>) -> Option<String> {
    match v {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Object(o)) => o.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_fallback_matches_encoding_qwen4_no_newlines() {
        let eng = ChatTemplateEngine::from_raw(None, String::new(), "<|im_end|>".into())
            .unwrap()
            .with_qwen4(true);
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some("hi".into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let no_think = eng.render(&msgs, None, true, false).unwrap();
        assert!(no_think.ends_with("<|im_start|>assistant\n<think></think>"));
        let think = eng.render(&msgs, None, true, true).unwrap();
        assert!(think.ends_with("<|im_start|>assistant\n<think>"));
    }
}
