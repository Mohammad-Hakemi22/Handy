//! CPU recognition in the same isolated worker as the GGUF engines. TinyASR
//! borrows its weights for a live session, which ends on finalize or reset.

use super::{LoadedInfo, Response};
use crate::managers::model::tinyasr::vad_path;
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use tinyasr::{Event, Files, Models, Session, Transcription, Word, DEFAULT_BEAM, SAMPLE_RATE};
use transcribe_cpp::{Capabilities, StreamText, StreamUpdate, Transcript};

pub(super) struct Recognizer {
    models: Models,
    language: &'static str,
}

fn unpack(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    GzDecoder::new(File::open(path)?)
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "TinyASR model exceeds size limit",
        ));
    }
    Ok(bytes)
}

impl Recognizer {
    pub(super) fn load(path: &Path, language: &'static str) -> Result<(Self, LoadedInfo), String> {
        let mut models = Models::load(Files {
            asr: &unpack(path, 64 << 20).map_err(|e| format!("Failed to unpack TinyASR: {e}"))?,
            vad: &unpack(&vad_path(path), 4 << 20)
                .map_err(|e| format!("Failed to unpack TinyASR VAD: {e}"))?,
        })
        .map_err(|e| format!("Failed to load TinyASR: {e}"))?;
        if !models.langs().contains(&language) {
            return Err(format!("TinyASR pack does not support {language}"));
        }
        models.set_threads(std::thread::available_parallelism().map_or(1, |n| n.get().min(4)));
        let info = LoadedInfo {
            arch: "tinyasr".into(),
            variant: language.into(),
            backend: "CPU".into(),
            device: "CPU".into(),
            device_uuid: None,
            on_gpu: false,
            capabilities: Capabilities {
                native_sample_rate: SAMPLE_RATE as i32,
                languages: vec![language.into()],
                translate_target_languages: vec![],
                max_timestamp_kind: Default::default(),
                supports_language_detect: false,
                supports_translate: false,
                supports_streaming: true,
                supports_spec_decode: false,
                max_audio_ms: 0,
            },
            supports_initial_prompt: false,
            supports_long_form: true,
            // Keep Handy's custom word correction: this decoder has no prompt API.
            supports_vocabulary: false,
        };
        Ok((Self { models, language }, info))
    }

    pub(super) fn run(&self, pcm: &[f32]) -> Transcript {
        let pieces = Transcription::new(&self.models, pcm, &[self.language], DEFAULT_BEAM);
        let mut text = String::new();
        append_words(&mut text, pieces.flatten(), false);
        Transcript {
            raw_text: text.clone(),
            text,
            ..Default::default()
        }
    }

    pub(super) fn stream(&self) -> Live<'_> {
        Live {
            session: Session::new(&self.models, &[self.language], Default::default()),
            text: StreamText::default(),
            samples: 0,
            revision: 0,
            committed_ms: 0,
        }
    }
}

fn append_words(text: &mut String, words: impl Iterator<Item = Word>, follows_prefix: bool) {
    for word in words {
        if !word.join && (follows_prefix || !text.is_empty()) {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
}

pub(super) struct Live<'a> {
    session: Session<'a>,
    text: StreamText,
    samples: i64,
    revision: i32,
    committed_ms: i64,
}

impl Live<'_> {
    pub(super) fn feed(&mut self, pcm: &[f32]) -> Response {
        self.samples += pcm.len() as i64;
        let events = self.session.push(pcm);
        let update = self.apply(events, false);
        Response::Fed {
            update,
            text: update.result_changed.then(|| self.text.clone()),
        }
    }

    pub(super) fn finalize(&mut self) -> Response {
        let events = self.session.finish();
        let update = self.apply(events, true);
        Response::Finalized {
            update,
            text: std::mem::take(&mut self.text),
            language: None,
        }
    }

    fn apply(&mut self, events: Vec<Event>, is_final: bool) -> StreamUpdate {
        let mut committed_changed = false;
        let mut tentative_changed = false;
        for event in events {
            if matches!(event, Event::Replace(_)) {
                self.text.committed.clear();
            }
            match event {
                Event::Commit(words) | Event::Replace(words) => {
                    if let Some(last) = words.last() {
                        self.committed_ms = (last.end * 1000.0) as i64;
                    }
                    append_words(&mut self.text.committed, words.into_iter(), false);
                    committed_changed = true;
                    self.text.tentative.clear();
                    tentative_changed = true;
                }
                Event::Partial { open, tail } if !is_final => {
                    self.text.tentative.clear();
                    append_words(
                        &mut self.text.tentative,
                        open.into_iter().chain(tail),
                        !self.text.committed.is_empty(),
                    );
                    tentative_changed = true;
                }
                _ => {}
            }
        }
        let input_received_ms = self.samples * 1000 / i64::from(SAMPLE_RATE);
        if is_final {
            self.committed_ms = input_received_ms;
            tentative_changed |= !self.text.tentative.is_empty();
            self.text.tentative.clear();
        }
        let result_changed = committed_changed || tentative_changed || is_final;
        if result_changed {
            self.revision += 1;
            self.text.full = self.text.display();
        }
        StreamUpdate {
            result_changed,
            committed_changed,
            tentative_changed,
            is_final,
            revision: self.revision,
            input_received_ms,
            audio_committed_ms: self.committed_ms,
            buffered_ms: (input_received_ms - self.committed_ms).max(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_punctuation_and_preview_spacing() {
        let word = |text: &str, join| Word {
            text: text.into(),
            start: 0.,
            end: 0.,
            join,
        };
        let mut text = String::new();
        append_words(
            &mut text,
            [word("سلام", false), word("،", true)].into_iter(),
            false,
        );
        let mut tail = String::new();
        append_words(
            &mut tail,
            [word("Handy", false), word("!", true)].into_iter(),
            true,
        );
        assert_eq!(text + &tail, "سلام، Handy!");
    }

    #[test]
    fn corrupt_archive_cannot_load() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), b"invalid archive").unwrap();
        assert!(Recognizer::load(file.path(), "fa").is_err());
    }

    #[test]
    #[ignore = "requires installed packs and 16 kHz speech fixtures; see BUILD.md"]
    fn tinyasr_speech() {
        use crate::audio_toolkit::audio::read_wav_samples;
        use std::path::PathBuf;
        let dir = PathBuf::from(std::env::var_os("TINYASR_TEST_DIR").unwrap());
        for lang in ["fa", "en"] {
            let path = dir.join(format!("tinyasr-{lang}.tzf.gz"));
            let pcm = read_wav_samples(dir.join(format!("{lang}.wav"))).unwrap();
            let (model, info) = Recognizer::load(&path, lang).unwrap();
            assert_eq!(info.capabilities.languages, [lang]);
            let check = |text: &str| {
                assert!(text.contains(|c: char| c.is_ascii_alphabetic()), "{text}");
                assert_eq!(
                    text.chars()
                        .any(|c| ('\u{0600}'..='\u{06ff}').contains(&c) && c.is_alphabetic()),
                    lang == "fa",
                    "{text}"
                );
            };
            let batch = model.run(&pcm);
            check(&batch.text);
            let mut live = model.stream();
            let mut preview = false;
            for chunk in pcm.chunks(1600) {
                if let Response::Fed {
                    text: Some(text), ..
                } = live.feed(chunk)
                {
                    assert_eq!(text.full, text.display());
                    preview |= !text.full.is_empty();
                }
            }
            assert!(preview);
            let Response::Finalized { update, text, .. } = live.finalize() else {
                panic!()
            };
            assert!(update.is_final);
            assert_eq!(update.buffered_ms, 0);
            assert!(text.tentative.is_empty());
            assert_eq!(text.committed, text.full);
            check(&text.full);
            println!("{lang} file: {}\n{lang} live: {}", batch.text, text.full);
        }
    }
}
