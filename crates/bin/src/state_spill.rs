//! Disk tier for prefix-cache checkpoints evicted from RAM.
//!
//! One file per checkpoint: `BKST0001 | u64 header_len | header JSON | tokens (u32 LE) | payload | mtp`.
//! Files are written to a temporary name and renamed, so a file under its final name is complete.
//! The header carries a fingerprint of everything that decides what the bytes mean (model files,
//! addons, engine build, `BAREKRNL_*` knobs); a file with another fingerprint is never loaded.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};

const MAGIC: &[u8; 8] = b"BKST0001";
const EXT: &str = "bkst";
const MAX_HEADER_BYTES: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpillHeader {
    pub fingerprint: u64,
    pub addon_hash: u64,
    pub kv_len: usize,
    pub rope_pos_delta: i32,
    pub exact_first_tok: Option<u32>,
    pub n_tokens: usize,
    pub payload_bytes: usize,
    pub mtp_bytes: usize,
    /// Where each state region sits inside the payload; owned by the checkpoint code.
    pub layout: serde_json::Value,
}

pub struct SpillState {
    pub header: SpillHeader,
    pub tokens: Vec<u32>,
    pub payload: Vec<u8>,
    pub mtp: Vec<u8>,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn file_name(addon_hash: u64, tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(addon_hash.to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    let hex: String = h.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("{hex}.{EXT}")
}

fn write_state(path: &Path, st: &SpillState) -> io::Result<()> {
    let header = serde_json::to_vec(&st.header).map_err(|e| invalid(&e.to_string()))?;
    let tmp = path.with_extension("tmp");
    let res = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(MAGIC)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(&header)?;
        let toks: Vec<u8> = st.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        f.write_all(&toks)?;
        f.write_all(&st.payload)?;
        f.write_all(&st.mtp)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Reads and validates the header and token prefix, leaving `f` at the start of the payload.
fn read_index_from(f: &mut fs::File) -> io::Result<(SpillHeader, Vec<u32>)> {
    let file_len = f.metadata()?.len();
    let mut fixed = [0u8; 16];
    f.read_exact(&mut fixed)?;
    if &fixed[..8] != MAGIC {
        return Err(invalid("bad magic"));
    }
    let header_len = u64::from_le_bytes(fixed[8..].try_into().unwrap());
    if header_len > MAX_HEADER_BYTES {
        return Err(invalid("header too large"));
    }
    let mut hb = vec![0u8; header_len as usize];
    f.read_exact(&mut hb)?;
    let header: SpillHeader = serde_json::from_slice(&hb).map_err(|e| invalid(&e.to_string()))?;
    let expect = (16 + header_len)
        .checked_add((header.n_tokens as u64).saturating_mul(4))
        .and_then(|v| v.checked_add(header.payload_bytes as u64))
        .and_then(|v| v.checked_add(header.mtp_bytes as u64));
    if expect != Some(file_len) {
        return Err(invalid("length does not match header"));
    }
    let mut tb = vec![0u8; header.n_tokens * 4];
    f.read_exact(&mut tb)?;
    let tokens = tb.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    Ok((header, tokens))
}

fn read_state(path: &Path) -> io::Result<SpillState> {
    let mut f = fs::File::open(path)?;
    let (header, tokens) = read_index_from(&mut f)?;
    let mut payload = vec![0u8; header.payload_bytes];
    f.read_exact(&mut payload)?;
    let mut mtp = vec![0u8; header.mtp_bytes];
    f.read_exact(&mut mtp)?;
    Ok(SpillState { header, tokens, payload, mtp })
}

fn hash_tree(h: &mut Sha256, path: &Path, depth: usize) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    h.update(path.as_os_str().as_encoded_bytes());
    h.update(meta.len().to_le_bytes());
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    h.update(mtime.map_or(0, |d| d.as_nanos()).to_le_bytes());
    if meta.is_dir() && depth > 0 {
        let mut kids: Vec<PathBuf> = fs::read_dir(path).into_iter().flatten().flatten().map(|d| d.path()).collect();
        kids.sort();
        for k in kids {
            hash_tree(h, &k, depth - 1);
        }
    }
}

/// Identity of a serving configuration: path, size and modification time of every file under
/// `dirs` (model, addons, draft model), the engine binary, every `BAREKRNL_*` variable except
/// the `BAREKRNL_STATE_*` ones, and `extra`. A checkpoint is only valid under the identity it
/// was written with. Never 0.
pub fn config_fingerprint(dirs: &[Option<&Path>], extra: &str) -> u64 {
    let mut h = Sha256::new();
    for d in dirs.iter().flatten() {
        hash_tree(&mut h, d, 3);
    }
    if let Ok(exe) = std::env::current_exe() {
        hash_tree(&mut h, &exe, 0);
    }
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("BAREKRNL_") && !k.starts_with("BAREKRNL_STATE_"))
        .collect();
    vars.sort();
    for (k, v) in vars {
        h.update(k.as_bytes());
        h.update([0]);
        h.update(v.as_bytes());
        h.update([0]);
    }
    h.update(extra.as_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()) | 1
}

/// A checkpoint file found at startup.
pub struct SpillEntry {
    pub path: PathBuf,
    pub bytes: u64,
    pub addon_hash: u64,
    pub tokens: Vec<u32>,
}

pub struct DiskTier {
    dir: PathBuf,
    fingerprint: u64,
    max_bytes: u64,
    /// 0 means no daily write limit.
    day_max_bytes: u64,
    used_bytes: u64,
    day: u64,
    day_written: u64,
    tx: mpsc::SyncSender<(PathBuf, SpillState)>,
    inflight: Arc<(Mutex<usize>, Condvar)>,
}

fn today() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() / 86_400)
}

impl DiskTier {
    /// Opens `dir`, deletes files this configuration cannot use (other fingerprint, damaged,
    /// leftover temporaries) and returns the usable ones.
    pub fn open(dir: &Path, fingerprint: u64, max_bytes: u64, day_max_bytes: u64) -> io::Result<(Self, Vec<SpillEntry>)> {
        fs::create_dir_all(dir)?;
        let mut entries = Vec::new();
        let mut used_bytes = 0u64;
        for de in fs::read_dir(dir)? {
            let path = de?.path();
            let ext = path.extension().and_then(|e| e.to_str());
            if ext == Some("tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if ext != Some(EXT) {
                continue;
            }
            match fs::File::open(&path).and_then(|mut f| Ok((read_index_from(&mut f)?, f.metadata()?.len()))) {
                Ok(((h, tokens), bytes)) if h.fingerprint == fingerprint && !tokens.is_empty() => {
                    used_bytes += bytes;
                    entries.push(SpillEntry { path, bytes, addon_hash: h.addon_hash, tokens });
                }
                _ => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        let (tx, rx) = mpsc::sync_channel::<(PathBuf, SpillState)>(1);
        let inflight = Arc::new((Mutex::new(0usize), Condvar::new()));
        let done = inflight.clone();
        std::thread::Builder::new().name("bk-state-spill".into()).spawn(move || {
            for (path, st) in rx {
                if let Err(e) = write_state(&path, &st) {
                    eprintln!("[barekrnl] state spill write failed for {}: {e}", path.display());
                }
                drop(st);
                *done.0.lock().unwrap() -= 1;
                done.1.notify_all();
            }
        })?;
        let tier = Self {
            dir: dir.to_path_buf(),
            fingerprint,
            max_bytes,
            day_max_bytes,
            used_bytes,
            day: today(),
            day_written: 0,
            tx,
            inflight,
        };
        Ok((tier, entries))
    }

    /// `BAREKRNL_STATE_DIR` + `BAREKRNL_STATE_DISK_GIB` enable the tier;
    /// `BAREKRNL_STATE_WRITE_GIB_PER_DAY` limits writes (unset: no limit).
    pub fn from_env(fingerprint: u64) -> Option<(Self, Vec<SpillEntry>)> {
        let gib = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) << 30;
        let dir = PathBuf::from(std::env::var_os("BAREKRNL_STATE_DIR")?);
        let max_bytes = gib("BAREKRNL_STATE_DISK_GIB");
        if max_bytes == 0 {
            return None;
        }
        match Self::open(&dir, fingerprint, max_bytes, gib("BAREKRNL_STATE_WRITE_GIB_PER_DAY")) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("[barekrnl] state spill disabled: {}: {e}", dir.display());
                None
            }
        }
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Queues `st` for writing. `None` when it would break a budget or the writer is busy; the
    /// checkpoint is then dropped, as it was before the disk tier existed.
    // ponytail: the daily write counter restarts with the process; persist it if restarts
    // become frequent enough to matter for drive wear.
    pub fn spill(&mut self, st: SpillState) -> Option<(PathBuf, u64)> {
        let bytes = 16
            + serde_json::to_vec(&st.header).ok()?.len() as u64
            + st.tokens.len() as u64 * 4
            + st.payload.len() as u64
            + st.mtp.len() as u64;
        let day = today();
        if day != self.day {
            self.day = day;
            self.day_written = 0;
        }
        if self.used_bytes + bytes > self.max_bytes
            || (self.day_max_bytes > 0 && self.day_written + bytes > self.day_max_bytes)
        {
            return None;
        }
        let path = self.dir.join(file_name(st.header.addon_hash, &st.tokens));
        *self.inflight.0.lock().unwrap() += 1;
        if self.tx.try_send((path.clone(), st)).is_err() {
            *self.inflight.0.lock().unwrap() -= 1;
            return None;
        }
        self.used_bytes += bytes;
        self.day_written += bytes;
        Some((path, bytes))
    }

    /// Blocks until every queued write has finished.
    pub fn flush(&self) {
        let mut n = self.inflight.0.lock().unwrap();
        while *n > 0 {
            n = self.inflight.1.wait(n).unwrap();
        }
    }

    pub fn load(&self, path: &Path) -> io::Result<SpillState> {
        self.flush();
        let st = read_state(path)?;
        if st.header.fingerprint != self.fingerprint {
            return Err(invalid("fingerprint mismatch"));
        }
        Ok(st)
    }

    /// Deletes one checkpoint file and returns its bytes to the budget.
    pub fn forget(&mut self, path: &Path, bytes: u64) {
        self.flush();
        let _ = fs::remove_file(path);
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
    }

    /// Deletes every checkpoint file and switches to `fingerprint`. Used when the addon registry
    /// changes at runtime: addon hashes are then no longer comparable with any other process.
    pub fn purge(&mut self, fingerprint: u64) {
        self.flush();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for de in rd.flatten() {
                if de.path().extension().and_then(|e| e.to_str()) == Some(EXT) {
                    let _ = fs::remove_file(de.path());
                }
            }
        }
        self.used_bytes = 0;
        self.fingerprint = fingerprint;
    }
}

/// A queued write must reach the disk before the tier goes away: the next `open` deletes
/// temporaries, so an unfinished write would be lost.
impl Drop for DiskTier {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(fingerprint: u64, tokens: &[u32], payload: usize) -> SpillState {
        SpillState {
            header: SpillHeader {
                fingerprint,
                addon_hash: 7,
                kv_len: tokens.len(),
                rope_pos_delta: -3,
                exact_first_tok: Some(42),
                n_tokens: tokens.len(),
                payload_bytes: payload,
                mtp_bytes: 5,
                layout: serde_json::json!({"k": [1, 2]}),
            },
            tokens: tokens.to_vec(),
            payload: (0..payload).map(|i| i as u8).collect(),
            mtp: vec![9; 5],
        }
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bkst-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn round_trips_and_survives_reopen() {
        let dir = tmp_dir("rt");
        let (mut tier, found) = DiskTier::open(&dir, 11, 1 << 20, 0).unwrap();
        assert!(found.is_empty());
        let (path, bytes) = tier.spill(state(11, &[1, 2, 3], 300)).unwrap();
        let st = tier.load(&path).unwrap();
        assert_eq!(st.tokens, [1, 2, 3]);
        assert_eq!(st.payload, (0..300).map(|i| i as u8).collect::<Vec<_>>());
        assert_eq!(st.mtp, [9; 5]);
        assert_eq!(st.header.exact_first_tok, Some(42));
        assert_eq!(fs::metadata(&path).unwrap().len(), bytes);
        drop(tier);

        let (tier, found) = DiskTier::open(&dir, 11, 1 << 20, 0).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].addon_hash, found[0].tokens.as_slice()), (7, &[1u32, 2, 3][..]));
        assert_eq!(tier.used_bytes(), bytes);
        drop(tier);

        // Another fingerprint must not see the file, and removes it.
        let (_tier, found) = DiskTier::open(&dir, 12, 1 << 20, 0).unwrap();
        assert!(found.is_empty());
        assert!(!path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_files_and_enforces_budgets() {
        let dir = tmp_dir("bad");
        let (mut tier, _) = DiskTier::open(&dir, 1, 1000, 0).unwrap();
        let (path, bytes) = tier.spill(state(1, &[5, 6], 100)).unwrap();
        tier.flush();
        // Disk budget: a second state of the same size does not fit in 1000 bytes.
        assert!(tier.spill(state(1, &[5, 7], 1000)).is_none());
        assert!(tier.spill(state(1, &[5, 8], 2000)).is_none());
        // Truncation is detected.
        let full = fs::read(&path).unwrap();
        fs::write(&path, &full[..full.len() - 1]).unwrap();
        assert!(tier.load(&path).is_err());
        tier.forget(&path, bytes);
        assert_eq!(tier.used_bytes(), 0);
        drop(tier);

        // Daily write limit.
        let (mut tier, _) = DiskTier::open(&dir, 1, 1 << 20, 600).unwrap();
        assert!(tier.spill(state(1, &[1], 100)).is_some());
        tier.flush();
        assert!(tier.spill(state(1, &[2], 400)).is_none());
        // Purge removes files and changes the fingerprint.
        tier.purge(99);
        assert_eq!((tier.used_bytes(), tier.fingerprint()), (0, 99));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
