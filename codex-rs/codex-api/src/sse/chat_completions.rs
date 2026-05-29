//! SSE stream parser for the Chat Completions API (`/v1/chat/completions`).
//!
//! Converts the `chat.completion.chunk` delta format into the same
//! [`ResponseEvent`] stream that the Responses API parser produces, so the
//! rest of the codebase can remain wire-format agnostic.

use codex_client::ByteStream;

use crate::common::ResponseEvent;
use crate::error::ApiError;
use crate::telemetry::SseTelemetry;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use futures::StreamExt;
use serde::Deserialize;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing::debug;
use tracing::trace;

// ---------------------------------------------------------------------------
// Deserialization types for chat.completion.chunk SSE payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ChatChunk {
    id: Option<String>,
    choices: Option<Vec<ChatChunkChoice>>,
    usage: Option<ChatChunkUsage>,
    error: Option<ChatChunkError>,
}

#[derive(Debug, Deserialize)]
struct ChatChunkError {
    message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatChunkChoice {
    delta: Option<ChatDelta>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatDelta {
    #[allow(dead_code)]
    reasoning_content: Option<String>,
    role: Option<String>,
    content: Option<String>,
    tool_calls: Option<Vec<ChatDeltaToolCall>>,
}

#[derive(Debug, Deserialize)]
struct ChatDeltaToolCall {
    index: Option<usize>,
    id: Option<String>,
    function: Option<ChatDeltaFunction>,
}

#[derive(Debug, Deserialize)]
struct ChatDeltaFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatChunkUsage {
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    total_tokens: Option<i64>,
}

// ---------------------------------------------------------------------------
// Accumulator for streaming tool calls (deltas arrive piece by piece)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
}

// ---------------------------------------------------------------------------
// Main SSE processing loop
// ---------------------------------------------------------------------------

pub async fn process_chat_completions_sse(
    stream: ByteStream,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
    telemetry: Option<Arc<dyn SseTelemetry>>,
) {
    use eventsource_stream::Eventsource;

    let mut stream = stream.eventsource();
    let mut tool_calls: Vec<ToolCallAccumulator> = Vec::new();
    let mut assistant_text = String::new();
    let mut response_id = String::new();
    let mut created_sent = false;
    let mut text_item_added = false;
    let mut finished = false;
    let mut active_tool_call_index: Option<usize> = None;

    loop {
        let start = Instant::now();
        let response = timeout(idle_timeout, stream.next()).await;
        if let Some(t) = telemetry.as_ref() {
            t.on_sse_poll(&response, start.elapsed());
        }

        let sse = match response {
            Ok(Some(Ok(sse))) => sse,
            Ok(Some(Err(e))) => {
                debug!("Chat SSE Error: {e:#}");
                let _ = tx_event.send(Err(ApiError::Stream(e.to_string()))).await;
                return;
            }
            Ok(None) => {
                // Stream ended without [DONE]. If we already received a
                // finish_reason this is a normal close for providers that
                // don't send [DONE] (e.g. DashScope/qwen).
                emit_accumulated(
                    &tx_event,
                    &mut assistant_text,
                    &mut tool_calls,
                    &response_id,
                )
                .await;
                if finished {
                    let _ = tx_event
                        .send(Ok(ResponseEvent::Completed {
                            response_id: response_id.clone(),
                            token_usage: None,
                        }))
                        .await;
                } else {
                    let _ = tx_event
                        .send(Err(ApiError::Stream("stream closed before [DONE]".into())))
                        .await;
                }
                return;
            }
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream("idle timeout waiting for SSE".into())))
                    .await;
                return;
            }
        };

        let data = sse.data.trim();
        if data == "[DONE]" {
            // Flush any remaining accumulated content.
            emit_accumulated(
                &tx_event,
                &mut assistant_text,
                &mut tool_calls,
                &response_id,
            )
            .await;
            let _ = tx_event
                .send(Ok(ResponseEvent::Completed {
                    response_id: response_id.clone(),
                    token_usage: None,
                }))
                .await;
            return;
        }

        trace!("Chat SSE chunk: {data}");

        let chunk: ChatChunk = match serde_json::from_str(data) {
            Ok(c) => c,
            Err(e) => {
                // Try to parse as an error object.
                if let Ok(err_obj) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(err) = err_obj.get("error") {
                        let msg = err
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown error");
                        let _ = tx_event.send(Err(ApiError::Stream(msg.to_string()))).await;
                        return;
                    }
                }
                debug!("Failed to parse chat chunk: {e}, data: {data}");
                continue;
            }
        };

        if let Some(id) = &chunk.id {
            if response_id.is_empty() {
                response_id = id.clone();
            }
        }

        // Handle error responses embedded in the SSE stream.
        if let Some(err) = &chunk.error {
            let msg = err
                .message
                .as_deref()
                .unwrap_or("unknown error from provider");
            let _ = tx_event.send(Err(ApiError::Stream(msg.to_string()))).await;
            return;
        }

        if !created_sent {
            let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
            created_sent = true;
        }

        if let Some(choices) = chunk.choices {
            for choice in choices {
                if let Some(delta) = choice.delta {
                    // Text content delta — skip empty strings.
                    if let Some(text) = &delta.content {
                        if !text.is_empty() {
                            // Emit OutputItemAdded before the first text delta
                            // so downstream consumers know an assistant message
                            // is being streamed.
                            if !text_item_added {
                                let placeholder = ResponseItem::Message {
                                    id: None,
                                    role: "assistant".into(),
                                    content: vec![],
                                    end_turn: None,
                                    phase: None,
                                };
                                let _ = tx_event
                                    .send(Ok(ResponseEvent::OutputItemAdded(placeholder)))
                                    .await;
                                text_item_added = true;
                            }
                            assistant_text.push_str(text);
                            let _ = tx_event
                                .send(Ok(ResponseEvent::OutputTextDelta(text.clone())))
                                .await;
                        }
                    }

                    // Tool call deltas.
                    if let Some(tc_deltas) = &delta.tool_calls {
                        for tc in tc_deltas {
                            let idx = resolve_tool_call_delta_index(
                                tc,
                                &tool_calls,
                                active_tool_call_index,
                            );
                            while tool_calls.len() <= idx {
                                tool_calls.push(ToolCallAccumulator::default());
                            }
                            active_tool_call_index = Some(idx);
                            if let Some(id) = &tc.id {
                                tool_calls[idx].id = id.clone();
                            }
                            if let Some(f) = &tc.function {
                                if let Some(name) = &f.name {
                                    tool_calls[idx].name.push_str(name);
                                }
                                if let Some(args) = &f.arguments {
                                    tool_calls[idx].arguments.push_str(args);
                                }
                            }
                        }
                    }
                }

                // When finish_reason is a non-empty value, emit accumulated items.
                if choice
                    .finish_reason
                    .as_deref()
                    .is_some_and(|r| !r.is_empty())
                {
                    finished = true;
                    emit_accumulated(
                        &tx_event,
                        &mut assistant_text,
                        &mut tool_calls,
                        &response_id,
                    )
                    .await;
                    active_tool_call_index = None;
                }
            }
        }

        // Process usage if present — some providers (e.g. DashScope/qwen)
        // include usage in the same chunk as the final choice.
        if let Some(usage) = chunk.usage {
            let _ = tx_event
                .send(Ok(ResponseEvent::Completed {
                    response_id: response_id.clone(),
                    token_usage: Some(TokenUsage {
                        input_tokens: usage.prompt_tokens.unwrap_or(0),
                        output_tokens: usage.completion_tokens.unwrap_or(0),
                        total_tokens: usage.total_tokens.unwrap_or(0),
                        ..Default::default()
                    }),
                }))
                .await;
            return;
        }
    }
}

/// Flush accumulated assistant text and tool calls as `ResponseEvent` items.
async fn emit_accumulated(
    tx: &mpsc::Sender<Result<ResponseEvent, ApiError>>,
    text: &mut String,
    tool_calls: &mut Vec<ToolCallAccumulator>,
    _response_id: &str,
) {
    if !text.is_empty() {
        let item = ResponseItem::Message {
            id: None,
            role: "assistant".into(),
            content: vec![ContentItem::OutputText {
                text: std::mem::take(text),
            }],
            end_turn: None,
            phase: None,
        };
        let _ = tx.send(Ok(ResponseEvent::OutputItemDone(item))).await;
    }

    for tc in tool_calls.drain(..) {
        if tc.name.is_empty() {
            continue;
        }
        let arguments = normalize_tool_arguments(tc.arguments);
        let item = ResponseItem::FunctionCall {
            id: None,
            name: tc.name,
            namespace: None,
            arguments,
            call_id: tc.id,
        };
        let _ = tx.send(Ok(ResponseEvent::OutputItemDone(item))).await;
    }
}

fn normalize_tool_arguments(arguments: String) -> String {
    if arguments.trim().is_empty() {
        "{}".to_string()
    } else {
        arguments
    }
}

fn resolve_tool_call_delta_index(
    tc: &ChatDeltaToolCall,
    tool_calls: &[ToolCallAccumulator],
    active_tool_call_index: Option<usize>,
) -> usize {
    if let Some(index) = tc.index {
        return index;
    }

    if let Some(id) = tc.id.as_deref() {
        if let Some(index) = tool_calls.iter().position(|existing| existing.id == id) {
            return index;
        }
    }

    active_tool_call_index.unwrap_or(tool_calls.len())
}
