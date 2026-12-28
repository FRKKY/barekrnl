//! The files of a GGUF set, mapped: the released trunk comes in two shards.
//! `GgufReader::OpenFile` opens every shard of a set whichever one it is
//! given; its metadata are the first shard's and its tensors those of all.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use barekrnl_formats::gguf::{self, Gguf};
use barekrnl_hip::MappedFile;

/// Every file of one GGUF set, mapped, in shard order.
pub struct GgufFiles {
    paths: Vec<PathBuf>,
    files: Vec<Arc<MappedFile>>,
}

fn map(path: &Path) -> Result<Arc<MappedFile>, String> {
    MappedFile::open(path).map_err(|e| gguf::open_error(path, &e))
}

fn parse<'a>(path: &Path, file: &'a MappedFile) -> Result<Gguf<'a>, String> {
    Gguf::parse(file.bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

impl GgufFiles {
    /// Maps the file at `path` and, when it is one shard of a split set,
    /// every other shard.
    pub fn open(path: &Path) -> Result<Self, String> {
        let given = map(path)?;
        let paths = gguf::split_paths(path, &parse(path, &given)?)?;
        let files = paths
            .iter()
            .map(|shard| {
                if shard.file_name() == path.file_name() {
                    Ok(Arc::clone(&given))
                } else {
                    map(shard)
                }
            })
            .collect::<Result<_, _>>()?;
        let files = Self { paths, files };
        gguf::check_split(&files.parse()?)?;
        Ok(files)
    }

    /// The parsed headers, in shard order.
    pub fn parse(&self) -> Result<Vec<Gguf<'_>>, String> {
        std::iter::zip(&self.paths, &self.files)
            .map(|(path, file)| parse(path, file))
            .collect()
    }

    /// The files' paths, in shard order.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// The mapped files, in shard order.
    pub fn files(&self) -> &[Arc<MappedFile>] {
        &self.files
    }
}
