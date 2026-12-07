use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamDelta {
    Thinking(String),
    Text(String),
    ToolCallStart { id: String, name: String },
    ToolCallArgsDelta { index: usize, partial_json: String },
    ToolCallEnd { index: usize },
    Stopped,
}

/// Streaming parser ensuring:
/// 1. Multi-byte UTF-8 safety (Korean Hangul / emoji never emit U+FFFD across token boundaries).
/// 2. Multi-token stop-string holdback buffer (never leaks partial stop sequences to SSE).
/// 3. Incremental `<think>...</think>` + `<tool_call>{...}</tool_call>` state machine.
pub struct StreamingOutputParser {
    utf8_buf: Vec<u8>,
    text_holdback: String,
    stop_sequences: Vec<String>,
    in_thinking: bool,
    in_tool_call: bool,
    tool_buf: String,
    tool_count: usize,
    tool_header_emitted: bool,
    stopped: bool,
}

impl StreamingOutputParser {
    pub fn new(stop_sequences: Vec<String>, start_in_thinking: bool) -> Self {
        Self {
            utf8_buf: Vec::new(),
            text_holdback: String::new(),
            stop_sequences: stop_sequences.into_iter().filter(|s| !s.is_empty()).collect(),
            in_thinking: start_in_thinking,
            in_tool_call: false,
            tool_buf: String::new(),
            tool_count: 0,
            tool_header_emitted: false,
            stopped: false,
        }
    }

    /// Push raw token bytes; returns validated streaming deltas while holding back incomplete UTF-8 or potential stop/tag prefixes.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<StreamDelta> {
        if self.stopped {
            return Vec::new();
        }
        self.utf8_buf.extend_from_slice(bytes);
        let valid_up_to = match std::str::from_utf8(&self.utf8_buf) {
            Ok(_) => self.utf8_buf.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid_up_to > 0 {
            let valid_str = String::from_utf8_lossy(&self.utf8_buf[..valid_up_to]).into_owned();
            self.utf8_buf.drain(..valid_up_to);
            self.text_holdback.push_str(&valid_str);
        }
        self.process_holdback(false)
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if !self.utf8_buf.is_empty() {
            let lossy = String::from_utf8_lossy(&self.utf8_buf).into_owned();
            self.utf8_buf.clear();
            self.text_holdback.push_str(&lossy);
        }
        out.extend(self.process_holdback(true));
        out
    }

    fn process_holdback(&mut self, flush_all: bool) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        loop {
            if self.stopped || self.text_holdback.is_empty() {
                break;
            }
            // 1 & 2. Find earliest event among stop sequences and tags in chronological order
            let mut earliest_stop: Option<(usize, usize)> = None;
            for stop in &self.stop_sequences {
                if let Some(pos) = self.text_holdback.find(stop)
                    && earliest_stop.map(|(p, _)| pos < p).unwrap_or(true)
                {
                    earliest_stop = Some((pos, stop.len()));
                }
            }
            let tags = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
            let mut earliest_tag: Option<(usize, &str)> = None;
            for &tag in &tags {
                if let Some(pos) = self.text_holdback.find(tag)
                    && earliest_tag.map(|(p, _)| pos < p).unwrap_or(true)
                {
                    earliest_tag = Some((pos, tag));
                }
            }

            let tag_comes_first = match (earliest_tag, earliest_stop) {
                (Some((tp, _)), Some((sp, _))) => tp < sp,
                (Some(_), None) => true,
                _ => false,
            };

            if tag_comes_first {
                let (pos, tag) = earliest_tag.unwrap();
                let before = self.text_holdback[..pos].to_string();
                self.text_holdback.drain(..pos + tag.len());
                self.emit_tagged_chunk(&before, &mut deltas);
                match tag {
                    "<think>" => self.in_thinking = true,
                    "</think>" => self.in_thinking = false,
                    "<tool_call>" => {
                        self.in_tool_call = true;
                        self.tool_buf.clear();
                        self.tool_header_emitted = false;
                    }
                    "</tool_call>" if self.in_tool_call => {
                        self.flush_tool_call(&mut deltas);
                        self.in_tool_call = false;
                    }
                    _ => {}
                }
                continue;
            }

            if let Some((pos, _len)) = earliest_stop {
                let prefix = self.text_holdback[..pos].to_string();
                self.text_holdback.clear();
                self.emit_tagged_chunk(&prefix, &mut deltas);
                self.stopped = true;
                deltas.push(StreamDelta::Stopped);
                break;
            }

            if flush_all {
                let rem = std::mem::take(&mut self.text_holdback);
                self.emit_tagged_chunk(&rem, &mut deltas);
                break;
            }

            // 3. Hold back only an exact suffix that is a non-empty strict prefix of a stop sequence or tag
            let mut hold = 0usize;
            let hb = self.text_holdback.as_bytes();
            for pat in self
                .stop_sequences
                .iter()
                .map(|s| s.as_bytes())
                .chain(tags.iter().map(|t| t.as_bytes()))
            {
                let max_k = pat.len().saturating_sub(1).min(hb.len());
                for k in (hold + 1..=max_k).rev() {
                    if hb.ends_with(&pat[..k]) {
                        hold = k;
                        break;
                    }
                }
            }
            let mut safe_end = self.text_holdback.len().saturating_sub(hold);
            while safe_end > 0 && !self.text_holdback.is_char_boundary(safe_end) {
                safe_end -= 1;
            }
            if safe_end == 0 {
                break;
            }
            let safe = self.text_holdback[..safe_end].to_string();
            self.text_holdback.drain(..safe_end);
            self.emit_tagged_chunk(&safe, &mut deltas);
        }
        deltas
    }

    fn emit_tagged_chunk(&mut self, s: &str, deltas: &mut Vec<StreamDelta>) {
        if s.is_empty() {
            return;
        }
        if self.in_tool_call {
            self.tool_buf.push_str(s);
            if !self.tool_header_emitted
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(self.tool_buf.trim())
                && let Some(name) = v.get("name").and_then(|x| x.as_str())
            {
                let idx = self.tool_count;
                self.tool_count += 1;
                self.tool_header_emitted = true;
                deltas.push(StreamDelta::ToolCallStart {
                    id: format!("call_{idx}"),
                    name: name.to_string(),
                });
                if let Some(args) = v.get("arguments") {
                    deltas.push(StreamDelta::ToolCallArgsDelta {
                        index: idx,
                        partial_json: args.to_string(),
                    });
                }
            }
        } else if self.in_thinking {
            deltas.push(StreamDelta::Thinking(s.to_string()));
        } else {
            deltas.push(StreamDelta::Text(s.to_string()));
        }
    }

    fn flush_tool_call(&mut self, deltas: &mut Vec<StreamDelta>) {
        if !self.tool_header_emitted {
            let trimmed = self.tool_buf.trim();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("unknown");
                let idx = self.tool_count;
                self.tool_count += 1;
                deltas.push(StreamDelta::ToolCallStart {
                    id: format!("call_{idx}"),
                    name: name.to_string(),
                });
                let args = v
                    .get("arguments")
                    .map(|a| if a.is_string() { a.as_str().unwrap().to_string() } else { a.to_string() })
                    .unwrap_or_else(|| "{}".to_string());
                deltas.push(StreamDelta::ToolCallArgsDelta {
                    index: idx,
                    partial_json: args,
                });
                deltas.push(StreamDelta::ToolCallEnd { index: idx });
            } else if let Some((name, args_obj)) = parse_qwen_xml_tool_call(trimmed) {
                let idx = self.tool_count;
                self.tool_count += 1;
                deltas.push(StreamDelta::ToolCallStart {
                    id: format!("call_{idx}"),
                    name,
                });
                deltas.push(StreamDelta::ToolCallArgsDelta {
                    index: idx,
                    partial_json: args_obj.to_string(),
                });
                deltas.push(StreamDelta::ToolCallEnd { index: idx });
            }
        } else if self.tool_count > 0 {
            deltas.push(StreamDelta::ToolCallEnd {
                index: self.tool_count - 1,
            });
        }
    }
}

fn trim_edge_newline(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn coerce_qwen_param_value(raw: &str) -> serde_json::Value {
    let s = trim_edge_newline(raw);
    match s {
        "true" => return serde_json::Value::Bool(true),
        "false" => return serde_json::Value::Bool(false),
        "null" => return serde_json::Value::Null,
        _ => {}
    }
    if ((s.starts_with('{') && s.ends_with('}')) || (s.starts_with('[') && s.ends_with(']')))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(s)
    {
        return v;
    }
    if s.contains('.')
        && s.parse::<f64>().is_ok()
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(s)
    {
        return v;
    }
    let digits = s.strip_prefix('-').unwrap_or(s);
    if !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && !(digits.len() > 1 && digits.starts_with('0'))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(s)
    {
        return v;
    }
    serde_json::Value::String(s.to_string())
}

fn parse_qwen_xml_tool_call(raw: &str) -> Option<(String, serde_json::Value)> {
    let fstart = raw.find("<function=")?;
    let rest = &raw[fstart + "<function=".len()..];
    let fend = rest.find('>')?;
    let name = rest[..fend].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let after_header = &rest[fend + 1..];
    let body = match after_header.find("</function>") {
        Some(end) => &after_header[..end],
        None => after_header,
    };
    let mut map = serde_json::Map::new();
    let mut cur = body;
    while let Some(pstart) = cur.find("<parameter=") {
        let after_p = &cur[pstart + "<parameter=".len()..];
        let Some(kend) = after_p.find('>') else {
            break;
        };
        let key = after_p[..kend].trim().to_string();
        let after_k = &after_p[kend + 1..];
        if let Some(vend) = after_k.find("</parameter>") {
            map.insert(key, coerce_qwen_param_value(&after_k[..vend]));
            cur = &after_k[vend + "</parameter>".len()..];
        } else {
            map.insert(key, coerce_qwen_param_value(after_k));
            break;
        }
    }
    Some((name, serde_json::Value::Object(map)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_prefix_holdback_emits_token_zero_immediately_while_holding_partial_tags() {
        let mut p = StreamingOutputParser::new(vec!["<|im_end|>".to_string()], false);
        assert_eq!(p.push_bytes(b"#"), vec![StreamDelta::Text("#".to_string())]);
        assert_eq!(
            p.push_bytes(b"abc</thi"),
            vec![StreamDelta::Text("abc".to_string())]
        );
        assert_eq!(
            p.push_bytes(b"nk>ok"),
            vec![StreamDelta::Text("ok".to_string())]
        );
    }
}
