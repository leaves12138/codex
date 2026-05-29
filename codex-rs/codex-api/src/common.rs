use crate::error::ApiError;
use codex_protocol::config_types::ReasoningSummary as ReasoningSummaryConfig;
use codex_protocol::config_types::Verbosity as VerbosityConfig;
use codex_protocol::models::ResponseItem;
use codex_protocol::openai_models::ReasoningEffort as ReasoningEffortConfig;
use codex_protocol::protocol::RateLimitSnapshot;
use codex_protocol::protocol::TokenUsage;
use codex_protocol::protocol::W3cTraceContext;
use futures::Stream;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::pin::Pin;
use std::task::Context;
use std::task::Poll;
use tokio::sync::mpsc;

pub const WS_REQUEST_HEADER_TRACEPARENT_CLIENT_METADATA_KEY: &str = "ws_request_header_traceparent";
pub const WS_REQUEST_HEADER_TRACESTATE_CLIENT_METADATA_KEY: &str = "ws_request_header_tracestate";

/// Canonical input payload for the compaction endpoint.
#[derive(Debug, Clone, Serialize)]
pub struct CompactionInput<'a> {
    pub model: &'a str,
    pub input: &'a [ResponseItem],
    pub instructions: &'a str,
    pub tools: Vec<Value>,
    pub parallel_tool_calls: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextControls>,
}

/// Canonical input payload for the memory summarize endpoint.
#[derive(Debug, Clone, Serialize)]
pub struct MemorySummarizeInput {
    pub model: String,
    #[serde(rename = "traces")]
    pub raw_memories: Vec<RawMemory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RawMemory {
    pub id: String,
    pub metadata: RawMemoryMetadata,
    pub items: Vec<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RawMemoryMetadata {
    pub source_path: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct MemorySummarizeOutput {
    #[serde(rename = "trace_summary", alias = "raw_memory")]
    pub raw_memory: String,
    pub memory_summary: String,
}

#[derive(Debug)]
pub enum ResponseEvent {
    Created,
    OutputItemDone(ResponseItem),
    OutputItemAdded(ResponseItem),
    /// Emitted when the server includes `OpenAI-Model` on the stream response.
    /// This can differ from the requested model when backend safety routing applies.
    ServerModel(String),
    /// Emitted when `X-Reasoning-Included: true` is present on the response,
    /// meaning the server already accounted for past reasoning tokens and the
    /// client should not re-estimate them.
    ServerReasoningIncluded(bool),
    Completed {
        response_id: String,
        token_usage: Option<TokenUsage>,
    },
    OutputTextDelta(String),
    ReasoningSummaryDelta {
        delta: String,
        summary_index: i64,
    },
    ReasoningContentDelta {
        delta: String,
        content_index: i64,
    },
    ReasoningSummaryPartAdded {
        summary_index: i64,
    },
    RateLimits(RateLimitSnapshot),
    ModelsEtag(String),
}

#[derive(Debug, Serialize, Clone, PartialEq)]
pub struct Reasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffortConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummaryConfig>,
}

#[derive(Debug, Serialize, Default, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TextFormatType {
    #[default]
    JsonSchema,
}

#[derive(Debug, Serialize, Default, Clone, PartialEq)]
pub struct TextFormat {
    /// Format type used by the OpenAI text controls.
    pub r#type: TextFormatType,
    /// When true, the server is expected to strictly validate responses.
    pub strict: bool,
    /// JSON schema for the desired output.
    pub schema: Value,
    /// Friendly name for the format, used in telemetry/debugging.
    pub name: String,
}

/// Controls the `text` field for the Responses API, combining verbosity and
/// optional JSON schema output formatting.
#[derive(Debug, Serialize, Default, Clone, PartialEq)]
pub struct TextControls {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<OpenAiVerbosity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<TextFormat>,
}

#[derive(Debug, Serialize, Default, Clone, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiVerbosity {
    Low,
    #[default]
    Medium,
    High,
}

impl From<VerbosityConfig> for OpenAiVerbosity {
    fn from(v: VerbosityConfig) -> Self {
        match v {
            VerbosityConfig::Low => OpenAiVerbosity::Low,
            VerbosityConfig::Medium => OpenAiVerbosity::Medium,
            VerbosityConfig::High => OpenAiVerbosity::High,
        }
    }
}

#[derive(Debug, Serialize, Clone, PartialEq)]
pub struct ResponsesApiRequest {
    pub model: String,
    pub instructions: String,
    pub input: Vec<ResponseItem>,
    pub tools: Vec<serde_json::Value>,
    pub tool_choice: String,
    pub parallel_tool_calls: bool,
    pub reasoning: Option<Reasoning>,
    pub store: bool,
    pub stream: bool,
    pub include: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextControls>,
}

impl From<&ResponsesApiRequest> for ResponseCreateWsRequest {
    fn from(request: &ResponsesApiRequest) -> Self {
        Self {
            model: request.model.clone(),
            instructions: request.instructions.clone(),
            previous_response_id: None,
            input: request.input.clone(),
            tools: request.tools.clone(),
            tool_choice: request.tool_choice.clone(),
            parallel_tool_calls: request.parallel_tool_calls,
            reasoning: request.reasoning.clone(),
            store: request.store,
            stream: request.stream,
            include: request.include.clone(),
            service_tier: request.service_tier.clone(),
            prompt_cache_key: request.prompt_cache_key.clone(),
            text: request.text.clone(),
            generate: None,
            client_metadata: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ResponseCreateWsRequest {
    pub model: String,
    pub instructions: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    pub input: Vec<ResponseItem>,
    pub tools: Vec<Value>,
    pub tool_choice: String,
    pub parallel_tool_calls: bool,
    pub reasoning: Option<Reasoning>,
    pub store: bool,
    pub stream: bool,
    pub include: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextControls>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generate: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_metadata: Option<HashMap<String, String>>,
}

pub fn response_create_client_metadata(
    client_metadata: Option<HashMap<String, String>>,
    trace: Option<&W3cTraceContext>,
) -> Option<HashMap<String, String>> {
    let mut client_metadata = client_metadata.unwrap_or_default();

    if let Some(traceparent) = trace.and_then(|trace| trace.traceparent.as_deref()) {
        client_metadata.insert(
            WS_REQUEST_HEADER_TRACEPARENT_CLIENT_METADATA_KEY.to_string(),
            traceparent.to_string(),
        );
    }
    if let Some(tracestate) = trace.and_then(|trace| trace.tracestate.as_deref()) {
        client_metadata.insert(
            WS_REQUEST_HEADER_TRACESTATE_CLIENT_METADATA_KEY.to_string(),
            tracestate.to_string(),
        );
    }

    (!client_metadata.is_empty()).then_some(client_metadata)
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
#[allow(clippy::large_enum_variant)]
pub enum ResponsesWsRequest {
    #[serde(rename = "response.create")]
    ResponseCreate(ResponseCreateWsRequest),
}

pub fn create_text_param_for_request(
    verbosity: Option<VerbosityConfig>,
    output_schema: &Option<Value>,
) -> Option<TextControls> {
    if verbosity.is_none() && output_schema.is_none() {
        return None;
    }

    Some(TextControls {
        verbosity: verbosity.map(std::convert::Into::into),
        format: output_schema.as_ref().map(|schema| TextFormat {
            r#type: TextFormatType::JsonSchema,
            strict: true,
            schema: schema.clone(),
            name: "codex_output_schema".to_string(),
        }),
    })
}

pub struct ResponseStream {
    pub rx_event: mpsc::Receiver<Result<ResponseEvent, ApiError>>,
}

impl Stream for ResponseStream {
    type Item = Result<ResponseEvent, ApiError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx_event.poll_recv(cx)
    }
}

// ---------------------------------------------------------------------------
// Chat Completions wire-format types
// ---------------------------------------------------------------------------

/// A single message in the Chat Completions `messages` array.
#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: ChatMessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Content can be a plain string or an array of content parts.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatMessageContent {
    Text(String),
    Null,
    Parts(Vec<ChatContentPart>),
}

/// A content part in a Chat Completions message (multimodal support).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ChatContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ChatImageUrl },
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatImageUrl {
    pub url: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ChatToolCallFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// A tool definition in Chat Completions format.
#[derive(Debug, Clone, Serialize)]
pub struct ChatToolDef {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ChatToolDefFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolDefFunction {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// The request body for `/v1/chat/completions`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionsRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ChatToolDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<String>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ChatStreamOptions>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatStreamOptions {
    pub include_usage: bool,
}

/// Convert `ResponseItem` conversation history + system instructions into Chat
/// Completions `messages`.
pub fn build_chat_messages(instructions: &str, input: &[ResponseItem]) -> Vec<ChatMessage> {
    let mut messages = Vec::new();

    // Collect all developer messages and merge them into the system prompt.
    // Some providers (e.g. qwen) require system messages at the beginning
    // and do not recognise the "developer" role.
    let mut system_text = instructions.to_string();
    for item in input {
        if let ResponseItem::Message { role, content, .. } = item {
            if role == "developer" {
                let text: String = content
                    .iter()
                    .filter_map(|c| match c {
                        codex_protocol::models::ContentItem::InputText { text: t }
                        | codex_protocol::models::ContentItem::OutputText { text: t } => {
                            Some(t.as_str())
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if !text.is_empty() {
                    system_text.push_str("\n\n");
                    system_text.push_str(&text);
                }
            }
        }
    }

    if !system_text.is_empty() {
        messages.push(ChatMessage {
            role: "system".into(),
            content: ChatMessageContent::Text(system_text),
            tool_calls: None,
            tool_call_id: None,
        });
    }

    let mut pending_assistant_message: Option<ChatMessage> = None;

    for item in input {
        match item {
            ResponseItem::Message { role, content, .. } if role != "developer" => {
                flush_pending_assistant_message(&mut messages, &mut pending_assistant_message);

                let message = ChatMessage {
                    role: role.clone(),
                    content: chat_message_content_from_items(content),
                    tool_calls: None,
                    tool_call_id: None,
                };
                if role == "assistant" {
                    pending_assistant_message = Some(message);
                } else {
                    messages.push(message);
                }
            }
            ResponseItem::FunctionCall {
                name,
                arguments,
                call_id,
                ..
            } => {
                let message = pending_assistant_message.get_or_insert_with(|| ChatMessage {
                    role: "assistant".into(),
                    content: ChatMessageContent::Text(" ".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                });
                ensure_tool_call_message_content(&mut message.content);
                message
                    .tool_calls
                    .get_or_insert_with(Vec::new)
                    .push(ChatToolCall {
                        id: call_id.clone(),
                        call_type: "function".into(),
                        function: ChatToolCallFunction {
                            name: name.clone(),
                            arguments: arguments.clone(),
                        },
                    });
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                flush_pending_assistant_message(&mut messages, &mut pending_assistant_message);
                messages.push(ChatMessage {
                    role: "tool".into(),
                    content: ChatMessageContent::Text(output.to_string()),
                    tool_calls: None,
                    tool_call_id: Some(call_id.clone()),
                });
            }
            // Skip items that have no Chat Completions equivalent.
            _ => {}
        }
    }
    flush_pending_assistant_message(&mut messages, &mut pending_assistant_message);

    messages
}

fn flush_pending_assistant_message(
    messages: &mut Vec<ChatMessage>,
    pending_assistant_message: &mut Option<ChatMessage>,
) {
    if let Some(message) = pending_assistant_message.take() {
        messages.push(message);
    }
}

fn chat_message_content_from_items(
    content: &[codex_protocol::models::ContentItem],
) -> ChatMessageContent {
    let has_image = content
        .iter()
        .any(|c| matches!(c, codex_protocol::models::ContentItem::InputImage { .. }));
    if has_image {
        let parts: Vec<ChatContentPart> = content
            .iter()
            .filter_map(|c| match c {
                codex_protocol::models::ContentItem::InputText { text: t }
                | codex_protocol::models::ContentItem::OutputText { text: t } => {
                    Some(ChatContentPart::Text { text: t.clone() })
                }
                codex_protocol::models::ContentItem::InputImage { image_url } => {
                    Some(ChatContentPart::ImageUrl {
                        image_url: ChatImageUrl {
                            url: image_url.clone(),
                        },
                    })
                }
            })
            .collect();
        ChatMessageContent::Parts(parts)
    } else {
        let text = content
            .iter()
            .filter_map(|c| match c {
                codex_protocol::models::ContentItem::InputText { text: t }
                | codex_protocol::models::ContentItem::OutputText { text: t } => Some(t.as_str()),
                codex_protocol::models::ContentItem::InputImage { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("");
        ChatMessageContent::Text(text)
    }
}

fn ensure_tool_call_message_content(content: &mut ChatMessageContent) {
    match content {
        ChatMessageContent::Text(text) if text.is_empty() => {
            *text = " ".to_string();
        }
        ChatMessageContent::Null => {
            *content = ChatMessageContent::Text(" ".to_string());
        }
        ChatMessageContent::Parts(parts) if parts.is_empty() => {
            *content = ChatMessageContent::Text(" ".to_string());
        }
        ChatMessageContent::Text(_) | ChatMessageContent::Parts(_) => {}
    }
}

/// Convert `ToolSpec` list to Chat Completions tool definitions.
/// Only function-type tools are supported; others are silently skipped.
pub fn build_chat_tools(tools_json: &[Value]) -> Vec<ChatToolDef> {
    tools_json
        .iter()
        .filter_map(|tool| {
            let obj = tool.as_object()?;
            if obj.get("type")?.as_str()? != "function" {
                return None;
            }
            let name = obj.get("name")?.as_str()?.to_string();
            let description = obj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = obj
                .get("parameters")
                .cloned()
                .unwrap_or(Value::Object(Default::default()));
            Some(ChatToolDef {
                tool_type: "function".into(),
                function: ChatToolDefFunction {
                    name,
                    description,
                    parameters,
                },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use codex_protocol::models::ContentItem;
    use codex_protocol::models::FunctionCallOutputPayload;
    use pretty_assertions::assert_eq;
    use serde_json::json;

    #[test]
    fn build_chat_messages_merges_assistant_text_with_tool_calls() {
        let input = vec![
            ResponseItem::Message {
                id: None,
                role: "user".to_string(),
                content: vec![ContentItem::InputText {
                    text: "Do you have memory?".to_string(),
                }],
                end_turn: None,
                phase: None,
            },
            ResponseItem::Message {
                id: None,
                role: "assistant".to_string(),
                content: vec![ContentItem::OutputText {
                    text: "I will check.".to_string(),
                }],
                end_turn: None,
                phase: None,
            },
            ResponseItem::FunctionCall {
                id: None,
                name: "exec_command".to_string(),
                namespace: None,
                arguments: "{\"cmd\":\"cat memory\"}".to_string(),
                call_id: "call_1".to_string(),
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_1".to_string(),
                output: FunctionCallOutputPayload::from_text("memory output".to_string()),
            },
        ];

        let messages = serde_json::to_value(build_chat_messages("system", &input)).unwrap();

        assert_eq!(
            messages,
            json!([
                {"role":"system","content":"system"},
                {"role":"user","content":"Do you have memory?"},
                {
                    "role":"assistant",
                    "content":"I will check.",
                    "tool_calls":[{
                        "id":"call_1",
                        "type":"function",
                        "function":{
                            "name":"exec_command",
                            "arguments":"{\"cmd\":\"cat memory\"}"
                        }
                    }]
                },
                {"role":"tool","content":"memory output","tool_call_id":"call_1"}
            ])
        );
    }

    #[test]
    fn build_chat_messages_groups_tool_calls_without_assistant_text() {
        let input = vec![
            ResponseItem::Message {
                id: None,
                role: "user".to_string(),
                content: vec![ContentItem::InputText {
                    text: "Check both files.".to_string(),
                }],
                end_turn: None,
                phase: None,
            },
            ResponseItem::FunctionCall {
                id: None,
                name: "exec_command".to_string(),
                namespace: None,
                arguments: "{\"cmd\":\"cat one\"}".to_string(),
                call_id: "call_1".to_string(),
            },
            ResponseItem::FunctionCall {
                id: None,
                name: "exec_command".to_string(),
                namespace: None,
                arguments: "{\"cmd\":\"cat two\"}".to_string(),
                call_id: "call_2".to_string(),
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_1".to_string(),
                output: FunctionCallOutputPayload::from_text("one".to_string()),
            },
            ResponseItem::FunctionCallOutput {
                call_id: "call_2".to_string(),
                output: FunctionCallOutputPayload::from_text("two".to_string()),
            },
        ];

        let messages = serde_json::to_value(build_chat_messages("", &input)).unwrap();

        assert_eq!(
            messages,
            json!([
                {"role":"user","content":"Check both files."},
                {
                    "role":"assistant",
                    "content":" ",
                    "tool_calls":[
                        {
                            "id":"call_1",
                            "type":"function",
                            "function":{
                                "name":"exec_command",
                                "arguments":"{\"cmd\":\"cat one\"}"
                            }
                        },
                        {
                            "id":"call_2",
                            "type":"function",
                            "function":{
                                "name":"exec_command",
                                "arguments":"{\"cmd\":\"cat two\"}"
                            }
                        }
                    ]
                },
                {"role":"tool","content":"one","tool_call_id":"call_1"},
                {"role":"tool","content":"two","tool_call_id":"call_2"}
            ])
        );
    }
}
