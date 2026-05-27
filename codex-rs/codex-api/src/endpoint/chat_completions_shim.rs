use crate::common::ResponseEvent;
use crate::common::ResponseStream;
use crate::common::ResponsesApiRequest;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;
use crate::requests::Compression;
use codex_client::HttpTransport;
use codex_client::RequestCompression;
use codex_client::StreamResponse;
use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::ImageDetail;
use codex_protocol::models::LocalShellAction;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use http::HeaderMap;
use http::HeaderValue;
use http::Method;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use std::collections::HashMap;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;

const REQUEST_ID_HEADER: &str = "x-request-id";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolKind {
    Function,
    Custom,
    ToolSearch,
}

#[derive(Debug, Clone)]
struct ToolMapping {
    name: String,
    namespace: Option<String>,
    kind: ToolKind,
}

#[derive(Debug, Default)]
struct ToolCallAccumulator {
    id: Option<String>,
    chat_name: Option<String>,
    arguments: String,
    emitted_added: bool,
}

pub(crate) async fn stream_chat_completions_shim<T: HttpTransport>(
    session: &EndpointSession<T>,
    request: ResponsesApiRequest,
    extra_headers: HeaderMap,
    compression: Compression,
) -> Result<ResponseStream, ApiError> {
    let (body, tool_mappings) = chat_completions_body(request)?;
    let request_compression = match compression {
        Compression::None => RequestCompression::None,
        Compression::Zstd => RequestCompression::Zstd,
    };

    let stream_response = session
        .stream_with(
            Method::POST,
            "chat/completions",
            extra_headers,
            Some(body),
            |req| {
                req.headers.insert(
                    http::header::ACCEPT,
                    HeaderValue::from_static("text/event-stream"),
                );
                req.compression = request_compression;
            },
        )
        .await?;

    Ok(spawn_chat_completion_response_stream(
        stream_response,
        session.provider().stream_idle_timeout,
        tool_mappings,
    ))
}

fn spawn_chat_completion_response_stream(
    stream_response: StreamResponse,
    idle_timeout: Duration,
    tool_mappings: HashMap<String, ToolMapping>,
) -> ResponseStream {
    let upstream_request_id = stream_response
        .headers
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let (tx_event, rx_event) = mpsc::channel::<Result<ResponseEvent, ApiError>>(1600);
    tokio::spawn(async move {
        let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
        process_chat_completion_sse(stream_response, tx_event, idle_timeout, tool_mappings).await;
    });

    ResponseStream {
        rx_event,
        upstream_request_id,
    }
}

fn chat_completions_body(
    request: ResponsesApiRequest,
) -> Result<(Value, HashMap<String, ToolMapping>), ApiError> {
    let mut messages = Vec::new();
    if !request.instructions.trim().is_empty() {
        messages.push(json!({
            "role": "developer",
            "content": request.instructions,
        }));
    }

    for item in request.input {
        append_chat_messages_for_response_item(&mut messages, item);
    }

    let (tools, tool_mappings) = chat_tools_from_responses_tools(&request.tools)?;
    let mut body = json!({
        "model": request.model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "store": request.store,
    });

    if let Some(object) = body.as_object_mut() {
        if !tools.is_empty() {
            object.insert("tools".to_string(), Value::Array(tools));
            object.insert(
                "tool_choice".to_string(),
                chat_tool_choice(&request.tool_choice),
            );
            object.insert(
                "parallel_tool_calls".to_string(),
                Value::Bool(request.parallel_tool_calls),
            );
        }
        if let Some(response_format) = chat_response_format(request.text.as_ref()) {
            object.insert("response_format".to_string(), response_format);
        }
        if let Some(verbosity) = chat_verbosity(request.text.as_ref()) {
            object.insert("verbosity".to_string(), verbosity);
        }
        if let Some(service_tier) = request.service_tier {
            object.insert("service_tier".to_string(), Value::String(service_tier));
        }
        if let Some(prompt_cache_key) = request.prompt_cache_key {
            object.insert(
                "prompt_cache_key".to_string(),
                Value::String(prompt_cache_key),
            );
        }
        if let Some(reasoning) = request.reasoning
            && let Some(effort) = reasoning.effort
            && let Ok(value) = serde_json::to_value(effort)
        {
            object.insert("reasoning_effort".to_string(), value);
        }
        if let Some(metadata) = request.client_metadata {
            object.insert("metadata".to_string(), json!(metadata));
        }
    }

    Ok((body, tool_mappings))
}

fn append_chat_messages_for_response_item(messages: &mut Vec<Value>, item: ResponseItem) {
    match item {
        ResponseItem::Message { role, content, .. } => {
            messages.push(json!({
                "role": chat_role(&role),
                "content": chat_content_for_items(&role, content),
            }));
        }
        ResponseItem::FunctionCall {
            name,
            namespace,
            arguments,
            call_id,
            ..
        } => {
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": encode_chat_tool_name(namespace.as_deref(), &name),
                        "arguments": arguments,
                    }
                }],
            }));
        }
        ResponseItem::CustomToolCall {
            name,
            input,
            call_id,
            ..
        } => {
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "custom",
                    "custom": {
                        "name": encode_chat_tool_name(None, &name),
                        "input": input,
                    }
                }],
            }));
        }
        ResponseItem::ToolSearchCall {
            call_id: Some(call_id),
            arguments,
            ..
        } => {
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "tool_search",
                        "arguments": arguments.to_string(),
                    }
                }],
            }));
        }
        ResponseItem::LocalShellCall {
            call_id: Some(call_id),
            action,
            ..
        } => {
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "local_shell",
                        "arguments": local_shell_arguments(action),
                    }
                }],
            }));
        }
        ResponseItem::FunctionCallOutput { call_id, output }
        | ResponseItem::CustomToolCallOutput {
            call_id, output, ..
        } => {
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_output_text(&output),
            }));
        }
        ResponseItem::ToolSearchOutput {
            call_id, tools, ..
        } => {
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id.unwrap_or_else(|| "tool_search".to_string()),
                "content": Value::Array(tools).to_string(),
            }));
        }
        ResponseItem::Reasoning { .. }
        | ResponseItem::LocalShellCall { .. }
        | ResponseItem::WebSearchCall { .. }
        | ResponseItem::ImageGenerationCall { .. }
        | ResponseItem::Compaction { .. }
        | ResponseItem::CompactionTrigger
        | ResponseItem::ContextCompaction { .. }
        | ResponseItem::Other => {}
    }
}

fn chat_role(role: &str) -> &str {
    match role {
        "assistant" | "system" | "developer" | "tool" => role,
        _ => "user",
    }
}

fn local_shell_arguments(action: LocalShellAction) -> String {
    serde_json::to_string(&action).unwrap_or_else(|_| "{}".to_string())
}

fn chat_content_for_items(role: &str, content: Vec<ContentItem>) -> Value {
    let supports_parts = role == "user";
    if supports_parts
        && content
            .iter()
            .any(|item| matches!(item, ContentItem::InputImage { .. }))
    {
        let parts = content
            .into_iter()
            .filter_map(|item| match item {
                ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                    Some(json!({ "type": "text", "text": text }))
                }
                ContentItem::InputImage { image_url, detail } => {
                    let mut image = json!({ "url": image_url });
                    if let Some(detail) = detail
                        && let Some(object) = image.as_object_mut()
                    {
                        object.insert("detail".to_string(), Value::String(image_detail(detail)));
                    }
                    Some(json!({ "type": "image_url", "image_url": image }))
                }
            })
            .collect::<Vec<_>>();
        Value::Array(parts)
    } else {
        Value::String(
            content
                .into_iter()
                .filter_map(|item| match item {
                    ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                        Some(text)
                    }
                    ContentItem::InputImage { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }
}

fn image_detail(detail: ImageDetail) -> String {
    match detail {
        ImageDetail::Auto => "auto",
        ImageDetail::Low => "low",
        ImageDetail::High | ImageDetail::Original => "high",
    }
    .to_string()
}

fn tool_output_text(output: &FunctionCallOutputPayload) -> String {
    output.body.to_text().unwrap_or_else(|| output.to_string())
}

fn chat_tool_choice(tool_choice: &str) -> Value {
    match tool_choice {
        "none" | "required" => Value::String(tool_choice.to_string()),
        _ => Value::String("auto".to_string()),
    }
}

fn chat_response_format(text: Option<&crate::common::TextControls>) -> Option<Value> {
    let format = text.and_then(|text| text.format.as_ref())?;
    Some(json!({
        "type": "json_schema",
        "json_schema": {
            "name": format.name.clone(),
            "strict": format.strict,
            "schema": format.schema.clone(),
        }
    }))
}

fn chat_verbosity(text: Option<&crate::common::TextControls>) -> Option<Value> {
    text.and_then(|text| text.verbosity.as_ref())
        .and_then(|verbosity| serde_json::to_value(verbosity).ok())
}

fn chat_tools_from_responses_tools(
    tools: &[Value],
) -> Result<(Vec<Value>, HashMap<String, ToolMapping>), ApiError> {
    let mut chat_tools = Vec::new();
    let mut mappings = HashMap::new();
    for tool in tools {
        append_chat_tool(tool, None, &mut chat_tools, &mut mappings)?;
    }
    Ok((chat_tools, mappings))
}

fn append_chat_tool(
    tool: &Value,
    namespace: Option<&str>,
    chat_tools: &mut Vec<Value>,
    mappings: &mut HashMap<String, ToolMapping>,
) -> Result<(), ApiError> {
    match tool.get("type").and_then(Value::as_str) {
        Some("function") => {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return Ok(());
            };
            let chat_name = unique_chat_tool_name(namespace, name, mappings);
            mappings.insert(
                chat_name.clone(),
                ToolMapping {
                    name: name.to_string(),
                    namespace: namespace.map(str::to_string),
                    kind: ToolKind::Function,
                },
            );
            chat_tools.push(json!({
                "type": "function",
                "function": {
                    "name": chat_name,
                    "description": tool.get("description").cloned().unwrap_or(Value::String(String::new())),
                    "parameters": tool.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                    "strict": tool.get("strict").cloned().unwrap_or(Value::Bool(false)),
                }
            }));
        }
        Some("namespace") => {
            let Some(namespace_name) = tool.get("name").and_then(Value::as_str) else {
                return Ok(());
            };
            if let Some(children) = tool.get("tools").and_then(Value::as_array) {
                for child in children {
                    append_chat_tool(child, Some(namespace_name), chat_tools, mappings)?;
                }
            }
        }
        Some("custom") => {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return Ok(());
            };
            let chat_name = unique_chat_tool_name(None, name, mappings);
            mappings.insert(
                chat_name.clone(),
                ToolMapping {
                    name: name.to_string(),
                    namespace: None,
                    kind: ToolKind::Custom,
                },
            );
            chat_tools.push(json!({
                "type": "custom",
                "custom": {
                    "name": chat_name,
                    "description": tool.get("description").cloned().unwrap_or(Value::String(String::new())),
                    "format": tool.get("format").cloned().unwrap_or_else(|| json!({"type":"text"})),
                }
            }));
        }
        Some("tool_search") => {
            let chat_name = unique_chat_tool_name(None, "tool_search", mappings);
            mappings.insert(
                chat_name.clone(),
                ToolMapping {
                    name: "tool_search".to_string(),
                    namespace: None,
                    kind: ToolKind::ToolSearch,
                },
            );
            chat_tools.push(json!({
                "type": "function",
                "function": {
                    "name": chat_name,
                    "description": tool.get("description").cloned().unwrap_or(Value::String(String::new())),
                    "parameters": tool.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                    "strict": false,
                }
            }));
        }
        Some(
            "web_search"
            | "web_search_preview"
            | "web_search_preview_2025_03_11"
            | "image_generation"
            | "file_search"
            | "code_interpreter"
            | "computer_use"
            | "computer_use_preview"
            | "mcp"
            | "shell",
        ) => {
            return Err(ApiError::InvalidRequest {
                message: format!(
                    "responses_api_shim = \"chat_completions\" does not support hosted Responses tool `{}`",
                    tool.get("type").and_then(Value::as_str).unwrap_or("unknown")
                ),
            });
        }
        Some(other) => {
            return Err(ApiError::InvalidRequest {
                message: format!(
                    "responses_api_shim = \"chat_completions\" cannot translate Responses tool `{other}`"
                ),
            });
        }
        None => {}
    }

    Ok(())
}

fn unique_chat_tool_name(
    namespace: Option<&str>,
    name: &str,
    mappings: &HashMap<String, ToolMapping>,
) -> String {
    let base = encode_chat_tool_name(namespace, name);
    if !mappings.contains_key(&base) {
        return base;
    }
    for index in 2.. {
        let suffix = format!("_{index}");
        let prefix_len = 64usize.saturating_sub(suffix.len());
        let candidate = format!("{}{}", truncate_chars(&base, prefix_len), suffix);
        if !mappings.contains_key(&candidate) {
            return candidate;
        }
    }
    unreachable!("unbounded loop always returns")
}

fn encode_chat_tool_name(namespace: Option<&str>, name: &str) -> String {
    let raw = namespace
        .map(|namespace| format!("{namespace}__{name}"))
        .unwrap_or_else(|| name.to_string());
    let sanitized = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect::<String>();
    let sanitized = sanitized.trim_matches('_');
    let sanitized = if sanitized.is_empty() {
        "tool".to_string()
    } else {
        sanitized.to_string()
    };
    truncate_chars(&sanitized, 64)
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

async fn process_chat_completion_sse(
    stream_response: StreamResponse,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
    tool_mappings: HashMap<String, ToolMapping>,
) {
    let mut stream = stream_response.bytes.eventsource();
    let mut state = ChatStreamState::new(tool_mappings);

    loop {
        let response = timeout(idle_timeout, stream.next()).await;
        let sse = match response {
            Ok(Some(Ok(sse))) => sse,
            Ok(Some(Err(e))) => {
                let _ = tx_event.send(Err(ApiError::Stream(e.to_string()))).await;
                return;
            }
            Ok(None) => {
                state.finish(&tx_event).await;
                return;
            }
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream("idle timeout waiting for SSE".into())))
                    .await;
                return;
            }
        };

        if sse.data.trim() == "[DONE]" {
            state.finish(&tx_event).await;
            return;
        }

        let chunk: ChatCompletionChunk = match serde_json::from_str(&sse.data) {
            Ok(chunk) => chunk,
            Err(e) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream(format!(
                        "failed to parse chat completions SSE: {e}"
                    ))))
                    .await;
                return;
            }
        };

        if let Some(usage) = chunk.usage {
            state.usage = Some(usage.into());
        }
        if let Some(id) = chunk.id {
            state.response_id = id;
        }
        if let Some(error) = chunk.error {
            let _ = tx_event
                .send(Err(ApiError::Stream(
                    error
                        .message
                        .unwrap_or_else(|| "chat completions stream error".to_string()),
                )))
                .await;
            return;
        }

        for choice in chunk.choices {
            state.apply_delta(choice.delta, &tx_event).await;
        }
    }
}

struct ChatStreamState {
    response_id: String,
    text: String,
    text_started: bool,
    text_done: bool,
    tool_calls: HashMap<usize, ToolCallAccumulator>,
    tool_mappings: HashMap<String, ToolMapping>,
    usage: Option<TokenUsage>,
}

impl ChatStreamState {
    fn new(tool_mappings: HashMap<String, ToolMapping>) -> Self {
        Self {
            response_id: format!("chatcmpl-shim-{}", chrono::Utc::now().timestamp_millis()),
            text: String::new(),
            text_started: false,
            text_done: false,
            tool_calls: HashMap::new(),
            tool_mappings,
            usage: None,
        }
    }

    async fn apply_delta(
        &mut self,
        delta: ChatCompletionDelta,
        tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>,
    ) {
        let text_delta = delta.content.or(delta.refusal);
        if let Some(content) = text_delta
            && !content.is_empty()
        {
            self.start_text(tx_event).await;
            self.text.push_str(&content);
            let _ = tx_event.send(Ok(ResponseEvent::OutputTextDelta(content))).await;
        }

        if let Some(tool_calls) = delta.tool_calls {
            if self.text_started && !self.text_done {
                self.finish_text(tx_event).await;
            }
            for tool_call in tool_calls {
                self.apply_tool_call_delta(tool_call, tx_event).await;
            }
        }
    }

    async fn start_text(&mut self, tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>) {
        if self.text_started {
            return;
        }
        self.text_started = true;
        let item = ResponseItem::Message {
            id: None,
            role: "assistant".to_string(),
            content: Vec::new(),
            phase: None,
        };
        let _ = tx_event.send(Ok(ResponseEvent::OutputItemAdded(item))).await;
    }

    async fn finish_text(&mut self, tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>) {
        if !self.text_started || self.text_done {
            return;
        }
        self.text_done = true;
        let item = ResponseItem::Message {
            id: None,
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                text: self.text.clone(),
            }],
            phase: None,
        };
        let _ = tx_event.send(Ok(ResponseEvent::OutputItemDone(item))).await;
    }

    async fn apply_tool_call_delta(
        &mut self,
        delta: ChatToolCallDelta,
        tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>,
    ) {
        let index = delta.index;
        let call = self.tool_calls.entry(index).or_default();
        if let Some(id) = delta.id {
            call.id = Some(id);
        }
        if let Some(function) = delta.function {
            if let Some(name) = function.name {
                call.chat_name = Some(name);
            }
            if let Some(arguments) = function.arguments {
                call.arguments.push_str(&arguments);
                if call.emitted_added {
                    let item_id = call.id.clone().unwrap_or_else(|| format!("call_{index}"));
                    let _ = tx_event
                        .send(Ok(ResponseEvent::ToolCallInputDelta {
                            item_id,
                            call_id: call.id.clone(),
                            delta: arguments,
                        }))
                        .await;
                }
            }
        }
        if let Some(custom) = delta.custom {
            if let Some(name) = custom.name {
                call.chat_name = Some(name);
            }
            if let Some(input) = custom.input {
                call.arguments.push_str(&input);
                if call.emitted_added {
                    let item_id = call.id.clone().unwrap_or_else(|| format!("call_{index}"));
                    let _ = tx_event
                        .send(Ok(ResponseEvent::ToolCallInputDelta {
                            item_id,
                            call_id: call.id.clone(),
                            delta: input,
                        }))
                        .await;
                }
            }
        }

        if !call.emitted_added
            && call.id.is_some()
            && call.chat_name.is_some()
            && let Some(item) = tool_call_item(call, &self.tool_mappings)
        {
            let item_id = call.id.clone().unwrap_or_else(|| format!("call_{index}"));
            let call_id = call.id.clone();
            let accumulated_arguments = call.arguments.clone();
            call.emitted_added = true;
            let _ = tx_event.send(Ok(ResponseEvent::OutputItemAdded(item))).await;
            if !accumulated_arguments.is_empty() {
                let _ = tx_event
                    .send(Ok(ResponseEvent::ToolCallInputDelta {
                        item_id,
                        call_id,
                        delta: accumulated_arguments,
                    }))
                    .await;
            }
        }
    }

    async fn finish(&mut self, tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>) {
        self.finish_text(tx_event).await;

        let mut indexes = self.tool_calls.keys().copied().collect::<Vec<_>>();
        indexes.sort_unstable();
        for index in indexes {
            if let Some(call) = self.tool_calls.get(&index)
                && let Some(item) = tool_call_item(call, &self.tool_mappings)
            {
                let _ = tx_event.send(Ok(ResponseEvent::OutputItemDone(item))).await;
            }
        }

        let _ = tx_event
            .send(Ok(ResponseEvent::Completed {
                response_id: self.response_id.clone(),
                token_usage: self.usage.clone(),
                end_turn: Some(true),
            }))
            .await;
    }
}

fn tool_call_item(
    call: &ToolCallAccumulator,
    mappings: &HashMap<String, ToolMapping>,
) -> Option<ResponseItem> {
    let call_id = call.id.clone()?;
    let chat_name = call.chat_name.clone()?;
    let mapping = mappings
        .get(&chat_name)
        .cloned()
        .unwrap_or_else(|| ToolMapping {
            name: chat_name.clone(),
            namespace: None,
            kind: ToolKind::Function,
        });

    match mapping.kind {
        ToolKind::Function => Some(ResponseItem::FunctionCall {
            id: None,
            name: mapping.name,
            namespace: mapping.namespace,
            arguments: call.arguments.clone(),
            call_id,
        }),
        ToolKind::Custom => Some(ResponseItem::CustomToolCall {
            id: None,
            status: None,
            call_id,
            name: mapping.name,
            input: custom_tool_input(&call.arguments),
        }),
        ToolKind::ToolSearch => Some(ResponseItem::ToolSearchCall {
            id: None,
            call_id: Some(call_id),
            status: None,
            execution: "client".to_string(),
            arguments: serde_json::from_str(&call.arguments).unwrap_or(Value::Null),
        }),
    }
}

fn custom_tool_input(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| {
            value
                .get("input")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| arguments.to_string())
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    choices: Vec<ChatCompletionChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
    #[serde(default)]
    error: Option<ChatCompletionError>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionError {
    #[serde(default)]
    message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChoice {
    delta: ChatCompletionDelta,
}

#[derive(Debug, Default, Deserialize)]
struct ChatCompletionDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    refusal: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallDelta {
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<ChatFunctionDelta>,
    #[serde(default)]
    custom: Option<ChatCustomDelta>,
}

#[derive(Debug, Deserialize)]
struct ChatFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCustomDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    input: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: i64,
    #[serde(default)]
    completion_tokens: i64,
    #[serde(default)]
    total_tokens: i64,
    #[serde(default)]
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<ChatCompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct ChatPromptTokensDetails {
    #[serde(default)]
    cached_tokens: i64,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: i64,
}

impl From<ChatUsage> for TokenUsage {
    fn from(value: ChatUsage) -> Self {
        Self {
            input_tokens: value.prompt_tokens,
            cached_input_tokens: value
                .prompt_tokens_details
                .map(|details| details.cached_tokens)
                .unwrap_or(0),
            output_tokens: value.completion_tokens,
            reasoning_output_tokens: value
                .completion_tokens_details
                .map(|details| details.reasoning_tokens)
                .unwrap_or(0),
            total_tokens: value.total_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codex_protocol::models::FunctionCallOutputBody;
    use codex_protocol::models::LocalShellExecAction;
    use codex_protocol::models::LocalShellStatus;
    use pretty_assertions::assert_eq;

    #[test]
    fn converts_responses_request_to_chat_body() {
        let request = ResponsesApiRequest {
            model: "gpt-test".to_string(),
            instructions: "Be terse".to_string(),
            input: vec![
                ResponseItem::Message {
                    id: None,
                    role: "user".to_string(),
                    content: vec![ContentItem::InputText {
                        text: "hi".to_string(),
                    }],
                    phase: None,
                },
                ResponseItem::FunctionCallOutput {
                    call_id: "call_1".to_string(),
                    output: FunctionCallOutputPayload {
                        body: FunctionCallOutputBody::Text("ok".to_string()),
                        success: None,
                    },
                },
            ],
            tools: vec![json!({
                "type": "function",
                "name": "exec_command",
                "description": "run command",
                "parameters": {"type":"object","properties":{"cmd":{"type":"string"}}},
                "strict": false,
            })],
            tool_choice: "auto".to_string(),
            parallel_tool_calls: false,
            reasoning: None,
            store: false,
            stream: true,
            include: Vec::new(),
            service_tier: None,
            prompt_cache_key: None,
            text: Some(crate::common::TextControls {
                verbosity: Some(crate::common::OpenAiVerbosity::Low),
                format: None,
            }),
            client_metadata: None,
        };

        let (body, mappings) = chat_completions_body(request).unwrap();

        assert_eq!(body["model"], "gpt-test");
        assert_eq!(body["messages"][0]["role"], "developer");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["store"], false);
        assert_eq!(body["verbosity"], "low");
        assert_eq!(body["tools"][0]["function"]["name"], "exec_command");
        assert_eq!(
            mappings.get("exec_command").map(|mapping| mapping.name.as_str()),
            Some("exec_command")
        );
    }

    #[test]
    fn custom_tool_call_item_extracts_input_argument() {
        let mut mappings = HashMap::new();
        mappings.insert(
            "apply_patch".to_string(),
            ToolMapping {
                name: "apply_patch".to_string(),
                namespace: None,
                kind: ToolKind::Custom,
            },
        );
        let call = ToolCallAccumulator {
            id: Some("call_1".to_string()),
            chat_name: Some("apply_patch".to_string()),
            arguments: json!({"input":"*** Begin Patch\n*** End Patch"}).to_string(),
            emitted_added: false,
        };

        let item = tool_call_item(&call, &mappings).unwrap();
        match item {
            ResponseItem::CustomToolCall { input, .. } => {
                assert_eq!(input, "*** Begin Patch\n*** End Patch");
            }
            other => panic!("expected custom tool call, got {other:?}"),
        }
    }

    #[test]
    fn custom_tool_uses_chat_custom_tool_shape() {
        let (tools, mappings) = chat_tools_from_responses_tools(&[json!({
            "type": "custom",
            "name": "apply_patch",
            "description": "apply patch",
            "format": {"type": "text"}
        })])
        .unwrap();

        assert_eq!(tools[0]["type"], "custom");
        assert_eq!(tools[0]["custom"]["name"], "apply_patch");
        assert_eq!(tools[0]["custom"]["format"]["type"], "text");
        assert_eq!(
            mappings.get("apply_patch").map(|mapping| mapping.kind),
            Some(ToolKind::Custom)
        );
    }

    #[test]
    fn direct_chat_custom_delta_becomes_custom_tool_call() {
        let mut mappings = HashMap::new();
        mappings.insert(
            "apply_patch".to_string(),
            ToolMapping {
                name: "apply_patch".to_string(),
                namespace: None,
                kind: ToolKind::Custom,
            },
        );
        let call = ToolCallAccumulator {
            id: Some("call_1".to_string()),
            chat_name: Some("apply_patch".to_string()),
            arguments: "*** Begin Patch\n*** End Patch".to_string(),
            emitted_added: false,
        };

        let item = tool_call_item(&call, &mappings).unwrap();
        match item {
            ResponseItem::CustomToolCall { input, .. } => {
                assert_eq!(input, "*** Begin Patch\n*** End Patch");
            }
            other => panic!("expected custom tool call, got {other:?}"),
        }
    }

    #[test]
    fn local_shell_history_becomes_chat_tool_call() {
        let request = ResponsesApiRequest {
            model: "gpt-test".to_string(),
            instructions: String::new(),
            input: vec![ResponseItem::LocalShellCall {
                id: None,
                call_id: Some("call_shell".to_string()),
                status: LocalShellStatus::Completed,
                action: LocalShellAction::Exec(LocalShellExecAction {
                    command: vec!["echo".to_string(), "hi".to_string()],
                    timeout_ms: Some(1000),
                    working_directory: Some("/tmp".to_string()),
                    env: None,
                    user: None,
                }),
            }],
            tools: Vec::new(),
            tool_choice: "auto".to_string(),
            parallel_tool_calls: false,
            reasoning: None,
            store: false,
            stream: true,
            include: Vec::new(),
            service_tier: None,
            prompt_cache_key: None,
            text: None,
            client_metadata: None,
        };

        let (body, _) = chat_completions_body(request).unwrap();
        assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call_shell");
        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["name"],
            "local_shell"
        );
        assert!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .contains("echo")
        );
    }

    #[test]
    fn hosted_responses_tools_fail_clearly() {
        let err = chat_tools_from_responses_tools(&[json!({
            "type": "web_search"
        })])
        .unwrap_err();

        assert!(matches!(
            err,
            ApiError::InvalidRequest { message } if message.contains("hosted Responses tool `web_search`")
        ));
    }
}
