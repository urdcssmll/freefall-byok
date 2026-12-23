use std::{env, io::Cursor, sync::{Arc, Mutex}};
use anyhow::{Context, Result, bail};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::multipart::{Form, Part};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use crate::wake::{audio::{MicEvent, MicStream}, fbank::SAMPLE_RATE};

pub struct VoiceRecorder {
    cancel: CancellationToken,
    samples: Arc<Mutex<Vec<f32>>>,
    task: tokio::task::JoinHandle<()>,
}

impl VoiceRecorder {
    pub fn start(mic_device: Option<&str>) -> Result<Self> {
        let cancel = CancellationToken::new();
        let mut mic = MicStream::open(mic_device, cancel.clone())?;
        let samples = Arc::new(Mutex::new(Vec::with_capacity(SAMPLE_RATE as usize * 15)));
        let buf = samples.clone();
        let task = tokio::spawn(async move {
            while let Some(ev) = mic.next_event().await {
                if let MicEvent::Samples(chunk) = ev
                    && let Ok(mut guard) = buf.lock()
                {
                    guard.extend_from_slice(&chunk);
                }
            }
        });
        Ok(Self { cancel, samples, task })
    }

    pub async fn stop_and_transcribe(self, groq_key: Option<String>) -> Result<String> {
        self.cancel.cancel();
        let _ = self.task.await;
        let pcm = self.samples.lock().map(|g| g.clone()).unwrap_or_default();
        if pcm.len() < (SAMPLE_RATE as usize / 4) {
            bail!("Recording too short — speak after clicking the mic button.");
        }
        let key = groq_key
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| env::var("GROQ_API_KEY").ok().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()))
            .context("Set your Groq API key under Model -> Groq -> Key & model… for voice input")?;

        let wav_bytes = encode_wav(&pcm)?;
        let part = Part::bytes(wav_bytes)
            .file_name("speech.wav")
            .mime_str("audio/wav")?;
        let form = Form::new()
            .part("file", part)
            .text("model", "whisper-large-v3-turbo")
            .text("response_format", "json");

        let resp = reqwest::Client::new()
            .post(concat!(concat!("https://", "api.", "groq.com"), "/openai/v1/audio/transcriptions"))
            .bearer_auth(key)
            .multipart(form)
            .send()
            .await
            .context("Sending audio to Groq Whisper")?;

        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or_default();
        if !status.is_success() {
            let msg = body["error"]["message"].as_str().unwrap_or("transcription failed");
            bail!("Groq Whisper ({status}): {msg}");
        }
        Ok(body["text"].as_str().unwrap_or("").trim().to_owned())
    }
}

fn encode_wav(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 44));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
            writer.write_sample(v)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}
