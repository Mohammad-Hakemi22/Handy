//! Telegram's two dictation packs. Each owns its small ONNX VAD so parallel
//! downloads, cancellation and deletion never touch another pack's files.

use super::{HttpDownloadOutcome, ModelInfo, ModelManager, ModelSource, ProgressTarget};
use anyhow::Result;
use hf_hub::api::tokio::CancellationToken;
use std::path::{Path, PathBuf};

const BASE: &str = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/fd84d0d9d53869464859e521b7e783ddae89f056/models";
const VAD_BYTES: u64 = 1_936_861;
const VAD_HASH: &str = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13";

pub(crate) struct Pack {
    pub(super) id: &'static str,
    pub(crate) language: &'static str,
    name: &'static str,
    filename: &'static str,
    remote: &'static str,
    bytes: u64,
    sha256: &'static str,
}

pub(super) const PACKS: &[Pack] = &[
    Pack {
        id: "tinyasr-fa",
        language: "fa",
        name: "TinyASR Persian",
        filename: "tinyasr-fa.tzf.gz",
        remote: "fa.tzf.gz",
        bytes: 35_815_690,
        sha256: "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f",
    },
    Pack {
        id: "tinyasr-en",
        language: "en",
        name: "TinyASR English",
        filename: "tinyasr-en.tzf.gz",
        remote: "en-ru-uk.tzf.gz",
        bytes: 33_400_935,
        sha256: "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    },
];

impl Pack {
    pub(super) fn complete(&self, path: &Path) -> bool {
        has_size(path, self.bytes) && has_size(&vad_path(path), VAD_BYTES)
    }

    pub(super) fn info(&self) -> ModelInfo {
        ModelInfo {
            id: self.id.into(),
            name: self.name.into(),
            description: "Telegram · INT4 · CPU".into(),
            filename: self.filename.into(),
            source: ModelSource::Url {
                url: format!("{BASE}/{}", self.remote),
                sha256: Some(self.sha256.into()),
            },
            size_mb: (self.bytes + VAD_BYTES).div_ceil(1024 * 1024),
            is_downloaded: false,
            is_downloading: false,
            partial_size: 0,
            accuracy_score: 0.0,
            speed_score: 0.0,
            supports_translation: false,
            is_recommended: false,
            supported_languages: vec![self.language.into()],
            supports_language_selection: false,
            is_custom: false,
            supports_streaming: true,
            supports_language_detection: false,
        }
    }
}

fn has_size(path: &Path, bytes: u64) -> bool {
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.len() == bytes)
}

pub(crate) fn pack_for(path: &Path) -> Option<&'static Pack> {
    let filename = path.file_name()?.to_str()?;
    PACKS.iter().find(|pack| pack.filename == filename)
}

pub(crate) fn vad_path(path: &Path) -> PathBuf {
    path.with_extension("vad.onnx.gz")
}

impl ModelManager {
    pub(super) async fn download_tinyasr_vad(
        &self,
        pack: &Pack,
        path: &Path,
        cancel: &CancellationToken,
    ) -> Result<Option<ProgressTarget>> {
        let mut target = ProgressTarget {
            model_id: pack.id.into(),
            total: Some(pack.bytes + VAD_BYTES),
            offset: 0,
        };
        let vad = vad_path(path);
        if !has_size(&vad, VAD_BYTES) {
            let partial = vad.with_extension("partial");
            let outcome = self
                .download_http_resumable(
                    &target,
                    &format!("{BASE}/silero_vad.onnx.gz"),
                    &partial,
                    Some(VAD_BYTES),
                    Some(VAD_HASH),
                    cancel,
                )
                .await?;
            if matches!(outcome, HttpDownloadOutcome::Cancelled) {
                return Ok(None);
            }
            std::fs::rename(partial, vad)?;
        }
        target.offset = VAD_BYTES;
        Ok(Some(target))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::model::model_files_present;
    use std::fs::File;

    #[test]
    fn packs_require_their_own_complete_recognizer_and_vad() {
        let dir = tempfile::tempdir().unwrap();
        for pack in PACKS {
            let path = dir.path().join(pack.filename);
            assert_eq!(pack_for(&path).unwrap().id, pack.id);
            assert!(!model_files_present(&path));
            let model = File::create(&path).unwrap();
            model.set_len(pack.bytes).unwrap();
            assert!(!model_files_present(&path));
            let vad = File::create(vad_path(&path)).unwrap();
            assert!(!model_files_present(&path));
            vad.set_len(VAD_BYTES).unwrap();
            assert!(model_files_present(&path));
            model.set_len(pack.bytes - 1).unwrap();
            assert!(!model_files_present(&path));
        }
    }
}
