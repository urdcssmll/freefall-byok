//! Vision model providers that can stand in for Skydive: Google Gemini and any
//! OpenAI-compatible `/chat/completions` endpoint.
use std::{env, fmt, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{StatusCode, Url, header};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::time::sleep;

use crate::options::Options;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
/// Requests made before a rate limit or server error is given up on.
const ATTEMPTS: u32 = 6;
/// A longer wait than this means a quota is used up, so fail instead.
const LONGEST_WAIT: u64 = 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// The built-in ChatGPT service.
    #[default]
    Skydive,
    Gemini,
    Groq,
    OpenRouter,
    Custom,
}

impl Provider {
    pub const ALL: [Self; 5] = [
        Self::Skydive,
        Self::Gemini,
        Self::Groq,
        Self::OpenRouter,
        Self::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Skydive => "Skydive",
            Self::Gemini => "Gemini",
            Self::Groq => "Groq",
            Self::OpenRouter => "OpenRouter",
            Self::Custom => "Custom",
        }
    }

    pub fn key_env(self) -> Option<&'static str> {
        match self {
            Self::Skydive => None,
            Self::Gemini => Some("GEMINI_API_KEY"),
            Self::Groq => Some("GROQ_API_KEY"),
            Self::OpenRouter => Some("OPENROUTER_API_KEY"),
            Self::Custom => Some("CUSTOM_API_KEY"),
        }
    }

    fn model_env(self) -> Option<&'static str> {
        match self {
            Self::Skydive => None,
            Self::Gemini => Some("GEMINI_MODEL"),
            Self::Groq => Some("GROQ_MODEL"),
            Self::OpenRouter => Some("OPENROUTER_MODEL"),
            Self::Custom => Some("CUSTOM_MODEL"),
        }
    }

    pub fn default_model(self) -> Option<&'static str> {
        match self {
            Self::Skydive | Self::Custom => None,
            Self::Gemini => Some("gemini-3.5-flash-lite"),
            Self::Groq => Some("meta-llama/llama-4-scout-17b-16e-instruct"),
            Self::OpenRouter => Some("google/gemma-4-26b-a4b-it:free"),
        }
    }

    fn default_base(self) -> Option<&'static str> {
        match self {
            Self::Skydive | Self::Custom => None,
            Self::Gemini => Some("https://generativelanguage.googleapis.com/v1beta"),
            Self::Groq => Some("https://api.groq.com/openai/v1"),
            Self::OpenRouter => Some("https://openrouter.ai/api/v1"),
        }
    }
}

/// What the person entered for one provider. Empty fields fall back to the
/// environment and then to the defaults.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Only used by the custom provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
}

// Options and the config file are printable, so keys must not be.
impl fmt::Debug for ProviderEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderEntry")
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .finish()
    }
}

impl ProviderEntry {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderSettings {
    /// The provider chosen in the bar. Unset follows the environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active: Option<Provider>,
    #[serde(skip_serializing_if = "ProviderEntry::is_empty")]
    pub gemini: ProviderEntry,
    #[serde(skip_serializing_if = "ProviderEntry::is_empty")]
    pub groq: ProviderEntry,
    #[serde(skip_serializing_if = "ProviderEntry::is_empty")]
    pub openrouter: ProviderEntry,
    #[serde(skip_serializing_if = "ProviderEntry::is_empty")]
    pub custom: ProviderEntry,
}

impl ProviderSettings {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn entry(&self, provider: Provider) -> Option<&ProviderEntry> {
        match provider {
            Provider::Skydive => None,
            Provider::Gemini => Some(&self.gemini),
            Provider::Groq => Some(&self.groq),
            Provider::OpenRouter => Some(&self.openrouter),
            Provider::Custom => Some(&self.custom),
        }
    }

    pub fn entry_mut(&mut self, provider: Provider) -> Option<&mut ProviderEntry> {
        match provider {
            Provider::Skydive => None,
            Provider::Gemini => Some(&mut self.gemini),
            Provider::Groq => Some(&mut self.groq),
            Provider::OpenRouter => Some(&mut self.openrouter),
            Provider::Custom => Some(&mut self.custom),
        }
    }
}

fn environment(name: &str) -> Option<String> {
    env::var(name).ok()
}

fn filled(value: Option<String>) -> Option<String> {
    value
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// The provider the environment asks for, if it names one.
pub fn env_default() -> Option<Provider> {
    [
        (Provider::Gemini, "GEMINI_API_KEY"),
        (Provider::Groq, "GROQ_API_KEY"),
        (Provider::OpenRouter, "OPENROUTER_API_KEY"),
        (Provider::Custom, "CUSTOM_API_BASE"),
    ]
    .into_iter()
    .find_map(|(provider, name)| filled(environment(name)).map(|_| provider))
}

/// The provider this run talks to.
pub fn active(opts: &Options) -> Provider {
    opts.loaded_config
        .providers
        .active
        .or_else(env_default)
        .unwrap_or_default()
}

/// Accept HTTPS anywhere and plain HTTP only on this computer.
fn custom_base(raw: &str) -> Result<String> {
    let base = raw.trim().trim_end_matches('/');
    let base = base.strip_suffix("/chat/completions").unwrap_or(base);
    let url = Url::parse(base).context("The custom API base is not a URL")?;
    let local = matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]")
    );
    ensure!(
        url.scheme() == "https" || url.scheme() == "http" && local,
        "The custom API base must use https, or http on localhost"
    );
    ensure!(
        url.username().is_empty() && url.password().is_none() && url.query().is_none(),
        "Put the key in the key field, not in the custom API base"
    );
    Ok(base.to_owned())
}

pub struct Client {
    http: reqwest::Client,
    pub provider: Provider,
    base: String,
    key: Option<String>,
    pub model: String,
}

impl Client {
    pub fn new(provider: Provider, settings: &ProviderSettings) -> Result<Self> {
        Self::resolve(provider, settings, environment)
    }

    /// Entries saved from the bar win over the environment.
    fn resolve(
        provider: Provider,
        settings: &ProviderSettings,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let entry = settings
            .entry(provider)
            .context("Skydive does not use an API key")?;
        let pick = |saved: &Option<String>, name: Option<&str>| {
            filled(saved.clone()).or_else(|| filled(name.and_then(&env)))
        };
        let key = pick(&entry.api_key, provider.key_env());
        // Local servers need no key.
        ensure!(
            key.is_some() || provider == Provider::Custom,
            "No API key for {}. Enter it in the bar or set {}",
            provider.name(),
            provider.key_env().unwrap_or_default()
        );
        let model = pick(&entry.model, provider.model_env())
            .or_else(|| provider.default_model().map(str::to_owned))
            .context("Set a model name (CUSTOM_MODEL)")?;
        ensure!(!model.chars().any(char::is_control), "Invalid model name");
        let base = match provider.default_base() {
            Some(base) => base.to_owned(),
            None => custom_base(
                &pick(&entry.base_url, Some("CUSTOM_API_BASE"))
                    .context("Set the custom API base (CUSTOM_API_BASE)")?,
            )?,
        };
        let model = if provider == Provider::Gemini {
            let model = model.strip_prefix("models/").unwrap_or(&model).to_owned();
            // It becomes part of the URL.
            ensure!(
                model
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b)),
                "Invalid Gemini model name"
            );
            model
        } else {
            model
        };
        let http = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            http,
            provider,
            base,
            key,
            model,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(provider: Provider, base: String) -> Self {
        Self {
            http: reqwest::Client::new(),
            provider,
            base,
            key: Some("test-key".into()),
            model: "fake".into(),
        }
    }

    fn redact(&self, text: &str) -> String {
        match &self.key {
            Some(key) => text.replace(key, "[key]"),
            None => text.to_owned(),
        }
    }

    /// Send with the key in a header, never in the URL, and keep it out of
    /// errors. Rate limits and server errors are retried with a growing delay.
    async fn call(&self, request: reqwest::RequestBuilder) -> Result<Value> {
        let name = self.provider.name();
        let request = match &self.key {
            Some(key) => {
                let gemini = self.provider == Provider::Gemini;
                let text = if gemini {
                    key.clone()
                } else {
                    format!("Bearer {key}")
                };
                let mut value = header::HeaderValue::from_str(&text)
                    .with_context(|| format!("The {name} API key has invalid characters"))?;
                value.set_sensitive(true);
                if gemini {
                    request.header("x-goog-api-key", value)
                } else {
                    request.header(header::AUTHORIZATION, value)
                }
            }
            None => request,
        };
        for attempt in 1u32.. {
            let reply = request
                .try_clone()
                .context("Request cannot be repeated")?
                .send()
                .await;
            let backoff = 1u64 << attempt;
            let wait = match reply {
                Ok(reply) => {
                    let status = reply.status();
                    let asked = reply
                        .headers()
                        .get(header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.trim().parse::<f64>().ok())
                        .map(|v| v.ceil() as u64);
                    let wait = asked.unwrap_or(backoff);
                    let transient =
                        status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                    if status.is_success() {
                        let body: Value = reply
                            .json()
                            .await
                            .with_context(|| format!("Reading the {name} response"))?;
                        // OpenRouter can report an upstream failure with status 200.
                        if let Some(message) = body["error"]["message"].as_str() {
                            bail!("{name}: {}", self.redact(message));
                        }
                        return Ok(body);
                    }
                    if !transient || attempt >= ATTEMPTS || wait > LONGEST_WAIT {
                        let body: Value = reply.json().await.unwrap_or_default();
                        let message = body["error"]["message"].as_str().unwrap_or("no details");
                        bail!("{name} returned {status}: {}", self.redact(message));
                    }
                    println!("[{name}] {status}; retrying in {wait}s");
                    wait
                }
                Err(e) if attempt < 3 && (e.is_connect() || e.is_timeout()) => backoff,
                Err(e) => bail!("Contacting {name}: {}", self.redact(&e.to_string())),
            };
            sleep(Duration::from_secs(wait)).await;
        }
        unreachable!("the last attempt returns")
    }

    /// Fail before connecting if the key or model is wrong, where the provider
    /// offers a free way to ask.
    pub async fn check(&self) -> Result<()> {
        let name = self.provider.name();
        let get = |path: String| self.call(self.http.get(format!("{}/{path}", self.base)));
        match self.provider {
            Provider::Gemini => {
                get(format!("models/{}", self.model))
                    .await
                    .with_context(|| format!("Checking Gemini model {}", self.model))?;
            }
            Provider::Groq => {
                let list = get("models".into())
                    .await
                    .with_context(|| format!("Checking the {name} key"))?;
                let known = list["data"]
                    .as_array()
                    .is_none_or(|models| models.iter().any(|m| m["id"] == self.model.as_str()));
                ensure!(
                    known,
                    "Groq does not offer {} to this key. Llama 4 Scout was retired for free and developer keys; try qwen/qwen3.8-27b",
                    self.model
                );
            }
            Provider::OpenRouter => {
                get("key".into())
                    .await
                    .with_context(|| format!("Checking the {name} key"))?;
            }
            // Compatible servers differ too much to probe.
            Provider::Custom | Provider::Skydive => {}
        }
        Ok(())
    }

    /// `history` holds messages in this provider's own format.
    pub async fn generate(
        &self,
        system: &str,
        history: &[Value],
        tools: &[Value],
    ) -> Result<Value> {
        let (url, body) = if self.provider == Provider::Gemini {
            (
                format!("{}/models/{}:generateContent", self.base, self.model),
                json!({
                    "systemInstruction": {"parts":[{"text":system}]},
                    "contents": history,
                    "tools": [{"functionDeclarations":tools}],
                }),
            )
        } else {
            let mut messages = vec![json!({"role":"system","content":system})];
            messages.extend_from_slice(history);
            let tools: Vec<Value> = tools
                .iter()
                .map(|tool| {
                    let mut function = tool.clone();
                    if function.get("parameters").is_none() {
                        function["parameters"] = json!({"type":"object","properties":{}});
                    }
                    json!({"type":"function","function":function})
                })
                .collect();
            (
                format!("{}/chat/completions", self.base),
                json!({"model":self.model,"messages":messages,"tools":tools,"tool_choice":"auto"}),
            )
        };
        self.call(self.http.post(url).json(&body)).await
    }

    fn text_part(&self, text: &str) -> Value {
        if self.provider == Provider::Gemini {
            json!({"text":text})
        } else {
            json!({"type":"text","text":text})
        }
    }

    fn image_part(&self, jpeg: &str) -> Value {
        if self.provider == Provider::Gemini {
            json!({"inlineData":{"mimeType":"image/jpeg","data":jpeg}})
        } else {
            json!({"type":"image_url","image_url":{"url":format!("data:image/jpeg;base64,{jpeg}")}})
        }
    }

    fn user_message(&self, parts: Vec<Value>) -> Value {
        if self.provider == Provider::Gemini {
            json!({"role":"user","parts":parts})
        } else {
            json!({"role":"user","content":parts})
        }
    }

    /// The first message of an instruction.
    pub fn task(&self, instruction: &str, jpeg: &str) -> Value {
        self.user_message(vec![
            self.text_part(&format!("Task: {instruction}")),
            self.image_part(jpeg),
        ])
    }

    /// Report what the calls did, show the screen again and pass on anything the
    /// person added meanwhile.
    pub fn results(&self, done: &[(Call, Value)], jpeg: &str, added: &[String]) -> Vec<Value> {
        let added = added
            .iter()
            .map(|text| self.text_part(&format!("The user adds: {text}")));
        if self.provider == Provider::Gemini {
            let mut parts: Vec<Value> = done
                .iter()
                .map(|(call, response)| {
                    let mut body = Map::new();
                    body.insert("name".into(), json!(call.name));
                    body.insert("response".into(), response.clone());
                    if let Some(id) = &call.wire_id {
                        body.insert("id".into(), id.clone());
                    }
                    json!({"functionResponse":body})
                })
                .collect();
            parts.push(self.image_part(jpeg));
            parts.extend(added);
            return vec![self.user_message(parts)];
        }
        // Tool messages cannot carry images, so the screenshot follows them.
        let mut messages: Vec<Value> = done
            .iter()
            .map(|(call, response)| {
                json!({"role":"tool","tool_call_id":call.id,"content":response.to_string()})
            })
            .collect();
        let mut parts = vec![
            self.text_part("Screenshot after those calls:"),
            self.image_part(jpeg),
        ];
        parts.extend(added);
        messages.push(self.user_message(parts));
        messages
    }

    pub fn parse(&self, reply: &Value) -> Result<Turn> {
        if self.provider == Provider::Gemini {
            parse_gemini(reply)
        } else {
            parse_openai(reply, self.provider.name())
        }
    }
}

/// One function call. `args` is an error when the model sent unreadable JSON.
pub struct Call {
    pub id: String,
    pub wire_id: Option<Value>,
    pub name: String,
    pub args: Result<Value, String>,
}

pub struct Turn {
    /// The model message to keep in the history.
    pub message: Value,
    pub texts: Vec<String>,
    pub calls: Vec<Call>,
}

fn parse_gemini(reply: &Value) -> Result<Turn> {
    let candidate = &reply["candidates"][0];
    let content = &candidate["content"];
    let Some(parts) = content["parts"].as_array() else {
        let reason = candidate["finishReason"]
            .as_str()
            .or_else(|| reply["promptFeedback"]["blockReason"].as_str())
            .unwrap_or("no content");
        bail!("Gemini returned no answer ({reason})");
    };
    let texts = parts
        .iter()
        .filter(|part| part["thought"].as_bool() != Some(true))
        .filter_map(|part| part["text"].as_str())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .collect();
    let calls = parts
        .iter()
        .filter_map(|part| part.get("functionCall"))
        .enumerate()
        .map(|(i, call)| Call {
            id: call["id"]
                .as_str()
                .map_or_else(|| format!("call-{i}"), str::to_owned),
            wire_id: call.get("id").cloned(),
            name: call["name"].as_str().unwrap_or_default().to_owned(),
            args: Ok(call["args"].clone()),
        })
        .collect();
    // Echoed unchanged, as thought signatures require.
    Ok(Turn {
        message: content.clone(),
        texts,
        calls,
    })
}

/// Drop reasoning that some open models put into their answer.
fn without_thinking(text: &str) -> &str {
    let text = text.trim();
    if let Some((_, answer)) = text.rsplit_once("</think>") {
        answer.trim()
    } else if text.starts_with("<think>") {
        ""
    } else {
        text
    }
}

fn parse_openai(reply: &Value, name: &str) -> Result<Turn> {
    let choice = &reply["choices"][0];
    let message = &choice["message"];
    ensure!(message.is_object(), "{name} returned no answer");
    let mut calls = Vec::new();
    let mut echoed_calls = Vec::new();
    for (i, call) in message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut echoed = call.clone();
        let id = call["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .map_or_else(|| format!("call-{i}"), str::to_owned);
        echoed["id"] = json!(id);
        echoed["type"] = json!("function");
        let raw = &call["function"]["arguments"];
        let args = match raw {
            Value::String(text) if text.trim().is_empty() => Ok(json!({})),
            Value::String(text) => serde_json::from_str(text)
                .map_err(|e| format!("The arguments were not valid JSON: {e}")),
            Value::Null => Ok(json!({})),
            // A few servers send an object. Echo it back as the string the API expects.
            other => {
                echoed["function"]["arguments"] = json!(other.to_string());
                Ok(other.clone())
            }
        };
        if args.is_err() {
            echoed["function"]["arguments"] = json!("{}");
        }
        echoed_calls.push(echoed);
        calls.push(Call {
            id,
            wire_id: None,
            name: call["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            args,
        });
    }
    let content = message["content"].as_str().unwrap_or_default();
    let answer = without_thinking(content);
    if calls.is_empty() && answer.is_empty() {
        let reason = choice["finish_reason"].as_str().unwrap_or("no content");
        bail!("{name} returned no answer ({reason})");
    }
    // Rebuilt rather than echoed: some servers reject their own extra fields.
    let mut echo = json!({"role":"assistant","content":answer});
    if !echoed_calls.is_empty() {
        echo["tool_calls"] = Value::Array(echoed_calls);
    }
    // OpenRouter needs this back for models that sign their reasoning.
    if let Some(details) = message.get("reasoning_details") {
        echo["reasoning_details"] = details.clone();
    }
    Ok(Turn {
        message: echo,
        texts: (!answer.is_empty())
            .then(|| answer.to_owned())
            .into_iter()
            .collect(),
        calls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_entries_win_and_keys_stay_unprinted() -> Result<()> {
        let mut settings = ProviderSettings::default();
        settings.groq.api_key = Some("saved-secret".into());
        let env = |name: &str| Some(format!("env-{name}"));
        let client = Client::resolve(Provider::Groq, &settings, env)?;
        assert_eq!(client.key.as_deref(), Some("saved-secret"));
        assert_eq!(client.model, "env-GROQ_MODEL");
        assert!(!format!("{settings:?}").contains("saved-secret"));
        Ok(())
    }

    #[test]
    fn custom_bases_need_https_away_from_this_computer() {
        assert_eq!(
            custom_base("http://localhost:11434/v1/chat/completions").unwrap(),
            "http://localhost:11434/v1"
        );
        assert!(custom_base("https://example.com/v1/").is_ok());
        assert!(custom_base("http://example.com/v1").is_err());
        assert!(custom_base("https://user:pw@example.com/v1").is_err());
    }

    #[test]
    fn openai_calls_round_trip() -> Result<()> {
        let turn = parse_openai(
            &json!({"choices":[{"message":{"content":null,"reasoning":"hm","tool_calls":[
                {"id":"a","function":{"name":"click","arguments":"{\"x\":5,\"y\":6}"}},
                {"id":"b","function":{"name":"wait","arguments":"{oops"}}
            ]}}]}),
            "Groq",
        )?;
        assert_eq!(turn.calls[0].args.as_ref().unwrap()["x"], 5);
        assert!(turn.calls[1].args.is_err());
        assert!(turn.message.get("reasoning").is_none());
        assert_eq!(turn.message["tool_calls"][1]["function"]["arguments"], "{}");
        Ok(())
    }
}
