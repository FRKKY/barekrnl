//! The renderer of the model's chat template (Mistral tokenizer v15,
//! `tokenizer.chat_template` of the GGUF), byte for byte and without a Jinja
//! engine (`text/nemochonk_chat_template.{hpp,cpp}`), with mistral-common's
//! normalization of string tool-call arguments; checked against jinja2
//! goldens with transformers' semantics
//! (`tests/fixtures/nemochonk_render_cases.json`).
//!
//! The template has no generation prompt: the prompt ends with `[/INST]` (or
//! `[/TOOL_RESULTS]`) and the model writes `[THINK]` or its answer itself. An
//! image part of a user or tool message renders as one image item, which
//! [`tokenize`] expands to the image's tokens as mistral-common's
//! `ImageEncoder` writes them; a user turn's single trailing image moves to
//! the front of the turn (mistral-common's `_maybe_put_image_first`).

use super::json::{self, Value};
use super::tokenizer::{TokenId, Tokenizer};

/// Control-token spellings the template writes.
pub mod control {
    pub const BOS: &str = "<s>";
    pub const EOS: &str = "</s>";
    pub const INST: &str = "[INST]";
    pub const INST_END: &str = "[/INST]";
    pub const TOOLS: &str = "[AVAILABLE_TOOLS]";
    pub const TOOLS_END: &str = "[/AVAILABLE_TOOLS]";
    pub const RESULTS: &str = "[TOOL_RESULTS]";
    pub const RESULTS_END: &str = "[/TOOL_RESULTS]";
    pub const CALLS: &str = "[TOOL_CALLS]";
    pub const ARGS: &str = "[ARGS]";
    pub const CALL_ID: &str = "[CALL_ID]";
    pub const SYSTEM: &str = "[SYSTEM_PROMPT]";
    pub const SYSTEM_END: &str = "[/SYSTEM_PROMPT]";
    pub const THINK: &str = "[THINK]";
    pub const THINK_END: &str = "[/THINK]";
    pub const SETTINGS: &str = "[MODEL_SETTINGS]";
    pub const SETTINGS_END: &str = "[/MODEL_SETTINGS]";
    pub const IMG: &str = "[IMG]";
    pub const IMG_BREAK: &str = "[IMG_BREAK]";
    pub const IMG_END: &str = "[IMG_END]";
}

/// How a media marker starts in string content; it ends with [`MEDIA_END`].
const MEDIA: &str = "<__media_";
const MEDIA_END: &str = "__>";

/// `ToolCall`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// `call.function.arguments`, written as mistral-common writes them: a
    /// JSON string is parsed and dumped again, one that is not JSON dumped as
    /// a JSON string, any other truthy value dumped, a falsy one (null, "",
    /// {}) written as `{}`.
    pub arguments: Value,
}

/// `ContentPart`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Thinking {
        text: String,
        /// `[/THINK]` follows.
        closed: bool,
    },
    /// An image with its index in the request, which [`tokenize`]'s grids
    /// go by; without one it renders as the text `[IMG]`.
    Image(Option<usize>),
    /// A part the template refuses.
    Other,
}

/// A message's content (`Message::content_kind` with `content` and `parts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    /// `None` in the request.
    None,
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Default for Content {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// `Message`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    /// system | user | assistant | tool; the template refuses others.
    pub role: String,
    pub content: Content,
    /// `reasoning_content` (or `reasoning`): rendered as
    /// `[THINK]...[/THINK]` before an assistant message's content.
    pub reasoning: String,
    pub tool_call_id: String,
    pub tool_calls: Vec<ToolCall>,
    /// An assistant message the model continues: no `</s>` after it.
    pub prefix: bool,
}

impl Message {
    /// A message with text content (`Message::Text`).
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Content::Text(text.into()),
            ..Self::default()
        }
    }
}

/// `RenderOptions`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderOptions {
    /// The template's `reasoning_effort`: low, high or max; none or an empty
    /// one is the template's default (high), any other value an error.
    pub reasoning_effort: Option<String>,
    /// OpenAI's `response_format` object: `json_schema` (its `schema`) or
    /// `json_object` (an object or array) joins `[MODEL_SETTINGS]` as
    /// `json_schema`.
    pub response_format: Option<Value>,
}

/// One item of a rendered prompt (`Rendered::Item`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    /// A control-token spelling.
    Control(&'static str),
    /// User data or framing between control tokens: it never parses special
    /// tokens, so a client cannot inject `[INST]`. Adjacent text is one item.
    Text(String),
    /// The tokens of the request's image with this index.
    Image(usize),
}

/// The prompt as control-token spellings, plain text and images
/// (`Rendered`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rendered {
    pub items: Vec<Item>,
    /// Items of the prefix new conversations are expected to repeat: through
    /// `[/AVAILABLE_TOOLS]` when tools are declared, else through the leading
    /// system prompts; 0 for none.
    pub shared_prefix_items: usize,
    /// The last run of user messages wrote its trailing image first; a
    /// following user message moves it back.
    pub last_image_moved: bool,
}

impl Rendered {
    /// The items' text, equal to the jinja2 output (`Text`).
    pub fn text(&self) -> String {
        self.items
            .iter()
            .map(|item| match item {
                Item::Control(spelling) => spelling,
                Item::Text(text) => text.as_str(),
                Item::Image(_) => control::IMG,
            })
            .collect()
    }

    fn control(&mut self, spelling: &'static str) {
        self.items.push(Item::Control(spelling));
    }

    fn plain(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(Item::Text(last)) = self.items.last_mut() {
            last.push_str(text);
        } else {
            self.items.push(Item::Text(text.to_owned()));
        }
    }

    fn image(&mut self, index: Option<usize>) {
        match index {
            Some(index) => self.items.push(Item::Image(index)),
            None => self.plain(control::IMG),
        }
    }
}

/// What a run of messages with one role holds (`ScanRun`).
#[derive(Default)]
struct Run<'m> {
    /// The run's single image, when it is the last of a user turn that also
    /// has text: it is written right after `[INST]`.
    leading_image: Option<LeadingImage<'m>>,
    /// The assistant message whose text loses its trailing spaces: the last
    /// one with text of a run without a thought.
    strip: Option<usize>,
}

/// How the image of a run was given.
#[derive(Clone, Copy)]
enum LeadingImage<'m> {
    Part(Option<usize>),
    /// The media marker in string content, to the end of the content.
    Marker(&'m str),
}

/// Scans the messages of the run that starts at `messages[start]`.
fn scan_run(messages: &[Message], start: usize) -> Run<'_> {
    let role = &messages[start].role;
    let mut thinks = false;
    let (mut images, mut texts) = (0, 0);
    // The last image and whether anything follows it.
    let mut image = None;
    let mut image_is_last = false;
    let mut last_text = None;
    for (index, message) in messages.iter().enumerate().skip(start) {
        if message.role != *role {
            break;
        }
        thinks |= !message.reasoning.is_empty();
        match &message.content {
            Content::None => {}
            Content::Text(content) => {
                let markers = if role == "user" {
                    content.matches(MEDIA).count()
                } else {
                    0
                };
                let ends_in_media = content.ends_with(MEDIA_END);
                let text_first =
                    !content.is_empty() && (markers == 0 || !content.starts_with(MEDIA));
                if text_first || (markers > 0 && !ends_in_media) {
                    texts += 1;
                    last_text = Some(index);
                }
                if markers > 0 {
                    images += markers;
                    image = content
                        .rfind(MEDIA)
                        .map(|at| LeadingImage::Marker(&content[at..]));
                    image_is_last = ends_in_media;
                } else if !content.is_empty() {
                    image_is_last = false;
                }
            }
            Content::Parts(parts) => {
                for part in parts {
                    match part {
                        ContentPart::Text(text) if !text.is_empty() => {
                            texts += 1;
                            image_is_last = false;
                            last_text = Some(index);
                        }
                        ContentPart::Text(_) | ContentPart::Other => {}
                        ContentPart::Image(index) => {
                            images += 1;
                            image_is_last = true;
                            image = Some(LeadingImage::Part(*index));
                        }
                        ContentPart::Thinking { .. } => thinks = true,
                    }
                }
            }
        }
    }
    Run {
        leading_image: image
            .filter(|_| role == "user" && images == 1 && image_is_last && texts > 0),
        strip: last_text.filter(|_| role == "assistant" && !thinks),
    }
}

/// The template's `content()` macro (`Content`). `text_before` says whether
/// the run already holds text, which a blank line separates from this
/// content; `image_moved` that the run's trailing image is written already;
/// `strip` that the last text loses its trailing spaces.
fn content(
    out: &mut Rendered,
    message: &Message,
    text_before: &mut bool,
    image_moved: bool,
    strip: bool,
) -> Result<(), String> {
    let role = message.role.as_str();
    let takes_images = role == "user" || role == "tool";
    let mut separator = if *text_before { "\n\n" } else { "" };
    match &message.content {
        Content::None => {}
        Content::Text(content) if content.is_empty() => {}
        Content::Text(content) => {
            let mut text = content.as_str();
            let marker = text.find(MEDIA).filter(|_| takes_images);
            if let Some(at) = marker {
                if image_moved && text.ends_with(MEDIA_END) {
                    text = &text[..at];
                }
                if text.starts_with(MEDIA) {
                    separator = "";
                }
                if text.is_empty() {
                    return Ok(());
                }
            }
            out.plain(separator);
            out.plain(if strip {
                text.trim_end_matches(' ')
            } else {
                text
            });
            *text_before = marker.is_none() || !text.ends_with(MEDIA_END);
        }
        Content::Parts(parts) => {
            let refused = || Err(format!("Unsupported content for {role}"));
            let last_text = parts
                .iter()
                .rposition(|part| matches!(part, ContentPart::Text(text) if !text.is_empty()))
                .filter(|_| strip);
            for (index, part) in parts.iter().enumerate() {
                match part {
                    ContentPart::Text(text) if text.is_empty() => {}
                    ContentPart::Text(text) => {
                        out.plain(std::mem::take(&mut separator));
                        out.plain(if last_text == Some(index) {
                            text.trim_end_matches(' ')
                        } else {
                            text
                        });
                        *text_before = true;
                    }
                    ContentPart::Image(_) if !takes_images => return refused(),
                    ContentPart::Image(_) if image_moved => {}
                    ContentPart::Image(image) => {
                        out.image(*image);
                        separator = "";
                        *text_before = false;
                    }
                    ContentPart::Thinking { text, closed } => {
                        if role != "assistant" {
                            return refused();
                        }
                        out.control(control::THINK);
                        out.plain(text);
                        separator = "";
                        *text_before = false;
                        if *closed {
                            out.control(control::THINK_END);
                        }
                    }
                    ContentPart::Other => return refused(),
                }
            }
        }
    }
    Ok(())
}

/// One tool result (`Result`).
fn tool_result(out: &mut Rendered, message: &Message) -> Result<(), String> {
    out.control(control::RESULTS);
    content(out, message, &mut false, false, false)?;
    out.control(control::RESULTS_END);
    Ok(())
}

/// The results of a run of tool messages: those of the calls before it in
/// the calls' order, then the others in theirs.
fn tool_results(
    out: &mut Rendered,
    calls: &[&ToolCall],
    results: &[&Message],
) -> Result<(), String> {
    for call in calls.iter().filter(|call| !call.id.is_empty()) {
        for result in results
            .iter()
            .filter(|result| result.tool_call_id == call.id)
        {
            tool_result(out, result)?;
        }
    }
    let listed = |id: &str| !id.is_empty() && calls.iter().any(|call| call.id == id);
    for result in results
        .iter()
        .filter(|result| !listed(&result.tool_call_id))
    {
        tool_result(out, result)?;
    }
    Ok(())
}

/// The text of a call's arguments (see [`ToolCall::arguments`]).
fn arguments_text(arguments: &Value) -> String {
    if !arguments.truthy() {
        return "{}".to_owned();
    }
    match arguments {
        Value::String(text) if let Ok(parsed) = json::parse(text.as_bytes()) => json::dump(&parsed),
        _ => json::dump(arguments),
    }
}

/// A JSON object of `members`.
fn object<const N: usize>(members: [(&str, Value); N]) -> Value {
    Value::Object(members.map(|(key, value)| (key.to_owned(), value)).into())
}

/// The `[AVAILABLE_TOOLS]` list.
fn tool_list(tools: &[Value]) -> Result<String, String> {
    let specs = tools
        .iter()
        .enumerate()
        .map(|(index, tool)| {
            let function = tool.find("function");
            let member = |key| function.and_then(|function| function.find(key));
            let name =
                member("name").ok_or_else(|| format!("tool {index} has no function name"))?;
            let truthy_or = |key, default| {
                member(key)
                    .filter(|value| value.truthy())
                    .cloned()
                    .unwrap_or(default)
            };
            Ok(object([
                ("type", Value::string("function")),
                (
                    "function",
                    object([
                        ("name", name.clone()),
                        ("description", truthy_or("description", Value::string(""))),
                        ("parameters", truthy_or("parameters", Value::object())),
                    ]),
                ),
            ]))
        })
        .collect::<Result<_, String>>()?;
    Ok(json::dump(&Value::Array(specs)))
}

/// The schema a `response_format` asks for, if any.
fn answer_schema(format: &Value) -> Result<Option<Value>, String> {
    match format.find("type") {
        Some(Value::String(kind)) if kind == "json_schema" => {
            let schema = format
                .find("json_schema")
                .and_then(|definition| definition.find("schema"))
                .ok_or("response_format json_schema has no schema")?;
            Ok(Some(schema)
                .filter(|schema| **schema != Value::Null)
                .cloned())
        }
        Some(Value::String(kind)) if kind == "json_object" => {
            let of_type = |kind| object([("type", Value::string(kind))]);
            Ok(Some(object([(
                "anyOf",
                Value::Array(vec![of_type("object"), of_type("array")]),
            )])))
        }
        _ => Ok(None),
    }
}

/// `[AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]` of the first user message
/// (`Settings`).
fn settings(out: &mut Rendered, tools: &[Value], options: &RenderOptions) -> Result<(), String> {
    if !tools.is_empty() {
        let list = tool_list(tools)?;
        out.control(control::TOOLS);
        out.plain(&list);
        out.control(control::TOOLS_END);
        out.shared_prefix_items = out.items.len();
    }
    let effort = match options.reasoning_effort.as_deref() {
        None | Some("") => "high",
        Some(effort @ ("low" | "high" | "max")) => effort,
        Some(_) => return Err("reasoning_effort must be low, high or max".to_owned()),
    };
    let mut settings = Value::object();
    if let Some(format) = &options.response_format
        && let Some(schema) = answer_schema(format)?
    {
        settings.set("json_schema", schema);
    }
    settings.set("reasoning_effort", Value::string(effort));
    out.control(control::SETTINGS);
    out.plain(&json::dump(&settings));
    out.control(control::SETTINGS_END);
    Ok(())
}

/// Renders `messages` with `tools`, OpenAI tool objects (`RenderChat`). The
/// error is the template's message where it raises, or what Jinja would fail
/// on.
pub fn render_chat(
    messages: &[Message],
    tools: &[Value],
    options: &RenderOptions,
) -> Result<Rendered, String> {
    let mut out = Rendered::default();
    let mut run = Run::default();
    let mut text_before = false;
    let mut leading_system = true;
    let mut first_user = true;
    let mut calls: Vec<&ToolCall> = Vec::new();
    let mut results: Vec<&Message> = Vec::new();
    out.control(control::BOS);
    for (index, message) in messages.iter().enumerate() {
        let role = message.role.as_str();
        let other_role = |neighbor: Option<&Message>| neighbor.is_none_or(|m| m.role != role);
        let first = other_role(index.checked_sub(1).map(|before| &messages[before]));
        let last = other_role(messages.get(index + 1));
        if first || role == "system" {
            text_before = false;
        }
        if first && matches!(role, "user" | "assistant") {
            run = scan_run(messages, index);
            if role == "user" {
                out.last_image_moved = run.leading_image.is_some();
            }
        }
        if role != "system" && std::mem::take(&mut leading_system) {
            // The tools, which come with the first user message, move the end
            // of the shared prefix behind them.
            out.shared_prefix_items = if index == 0 { 0 } else { out.items.len() };
        }
        match role {
            "system" => {
                out.control(control::SYSTEM);
                content(&mut out, message, &mut text_before, false, false)?;
                out.control(control::SYSTEM_END);
            }
            "user" => {
                if std::mem::take(&mut first_user) {
                    settings(&mut out, tools, options)?;
                }
                if first {
                    out.control(control::INST);
                    match run.leading_image {
                        Some(LeadingImage::Part(image)) => out.image(image),
                        Some(LeadingImage::Marker(marker)) => out.plain(marker),
                        None => {}
                    }
                }
                let image_moved = run.leading_image.is_some();
                content(&mut out, message, &mut text_before, image_moved, false)?;
                if last {
                    out.control(control::INST_END);
                }
            }
            "assistant" => {
                if !message.reasoning.is_empty() {
                    out.control(control::THINK);
                    out.plain(&message.reasoning);
                    out.control(control::THINK_END);
                    text_before = false;
                }
                let strip = run.strip == Some(index);
                content(&mut out, message, &mut text_before, false, strip)?;
                if first {
                    calls.clear();
                }
                calls.extend(&message.tool_calls);
                if last {
                    for call in &calls {
                        out.control(control::CALLS);
                        out.plain(&call.name);
                        out.control(control::ARGS);
                        out.plain(&arguments_text(&call.arguments));
                    }
                    if !message.prefix {
                        out.control(control::EOS);
                    }
                }
            }
            "tool" => {
                results.push(message);
                if last {
                    tool_results(&mut out, &calls, &results)?;
                    results.clear();
                    calls.clear();
                }
            }
            _ => return Err(format!("Unsupported role: {role}")),
        }
    }
    if leading_system {
        out.shared_prefix_items = if messages.is_empty() {
            0
        } else {
            out.items.len()
        };
    }
    Ok(out)
}

/// The longest trailing user turn (from `[INST]` to `[/INST]`) the prompt
/// cache prefills again on its next turn instead of snapshotting it
/// (`kShortUserTurnTokens`).
pub const SHORT_USER_TURN_TOKENS: usize = 64;

/// An image's token grid (`ImageTokens`): `cols` `[IMG]` per row and `rows`
/// rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageTokens {
    pub cols: usize,
    pub rows: usize,
}

/// Where an image's tokens are (`ImageSpan`): `first` is the prompt index of
/// its first token; it spans `(cols + 1) * rows` tokens, `[IMG_BREAK]` after
/// each row but the last and `[IMG_END]` after that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    pub image: usize,
    pub first: usize,
    pub grid: ImageTokens,
}

/// `PromptTokens`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptTokens {
    pub ids: Vec<TokenId>,
    /// The images in prompt order.
    pub images: Vec<ImageSpan>,
    /// Tokens of [`Rendered::shared_prefix_items`].
    pub shared_prefix_tokens: usize,
    /// When the prompt ends with a user turn's `[/INST]`: the tokens before
    /// the last `[INST]`, or through the turn's last image when it has one the
    /// template did not move, provided at most [`SHORT_USER_TURN_TOKENS`]
    /// follow; else 0. A following user turn merges into the same block (as
    /// mistral-common joins consecutive user messages), so only the tokens
    /// before its text are a prefix of the next prompt; an image ends with
    /// `[IMG_END]`, a control token, so the text after it tokenizes alone. A
    /// longer tail keeps the whole prompt as the snapshot: prefilling it
    /// again would cost more than the merge saves.
    pub stable_prefix_tokens: usize,
}

/// The ids of the image control tokens: `[IMG]`, `[IMG_BREAK]` and
/// `[IMG_END]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageIds {
    pub img: TokenId,
    pub row_break: TokenId,
    pub end: TokenId,
}

impl ImageIds {
    pub fn of(tokenizer: &Tokenizer) -> Option<Self> {
        let id = |spelling: &str| tokenizer.find_special(spelling.as_bytes());
        Some(Self {
            img: id(control::IMG)?,
            row_break: id(control::IMG_BREAK)?,
            end: id(control::IMG_END)?,
        })
    }
}

/// The prompt's tokens (`Tokenize`): control items as their tokens, text
/// items as plain text, the image item `k` as the tokens of `grids[k]`; each
/// image at most once.
pub fn tokenize(
    tokenizer: &Tokenizer,
    rendered: &Rendered,
    grids: &[ImageTokens],
) -> Result<PromptTokens, String> {
    let mut out = PromptTokens::default();
    let mut seen = vec![false; grids.len()];
    let mut image_ids = None;
    let mut last_inst = 0;
    let mut last_image_end = 0;
    for (index, item) in rendered.items.iter().enumerate() {
        if index == rendered.shared_prefix_items {
            out.shared_prefix_tokens = out.ids.len();
        }
        match item {
            Item::Control(spelling) => {
                if *spelling == control::INST {
                    last_inst = out.ids.len();
                }
                out.ids.push(
                    tokenizer
                        .find_special(spelling.as_bytes())
                        .ok_or_else(|| format!("vocabulary has no control token {spelling}"))?,
                );
            }
            Item::Text(text) => tokenizer.encode_ordinary(text.as_bytes(), &mut out.ids),
            Item::Image(image) => {
                let seen = seen
                    .get_mut(*image)
                    .filter(|seen| !**seen)
                    .ok_or_else(|| format!("image {image} has no token grid or appears twice"))?;
                *seen = true;
                let grid = grids[*image];
                if grid.cols == 0 || grid.rows == 0 {
                    return Err("empty image token grid".to_owned());
                }
                let ids = match image_ids {
                    Some(ids) => ids,
                    None => *image_ids.insert(
                        ImageIds::of(tokenizer)
                            .ok_or("vocabulary has no [IMG], [IMG_BREAK] or [IMG_END]")?,
                    ),
                };
                out.images.push(ImageSpan {
                    image: *image,
                    first: out.ids.len(),
                    grid,
                });
                for row in 1..=grid.rows {
                    out.ids.extend(std::iter::repeat_n(ids.img, grid.cols));
                    out.ids.push(if row == grid.rows {
                        ids.end
                    } else {
                        ids.row_break
                    });
                }
                last_image_end = out.ids.len();
            }
        }
    }
    if rendered.shared_prefix_items == rendered.items.len() {
        out.shared_prefix_tokens = out.ids.len();
    }
    // Through the last turn's last image (one the template did not move),
    // else before its [INST].
    let stable = if last_image_end > last_inst && !rendered.last_image_moved {
        last_image_end
    } else {
        last_inst
    };
    if rendered.items.last() == Some(&Item::Control(control::INST_END))
        && out.ids.len() - stable <= SHORT_USER_TURN_TOKENS
    {
        out.stable_prefix_tokens = stable;
    }
    Ok(out)
}
