//! Serves NemoChonk over the OpenAI chat API.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::channel;

use barekrnl_nemochonk::engine::{Engine, MAX_BATCH};
use barekrnl_nemochonk::gguf_files::GgufFiles;
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use barekrnl_serve::constraint::Constraints;
use barekrnl_serve::http::{App, router};
use barekrnl_serve::nemochonk::NemoChonk;
use barekrnl_serve::schedule::Scheduler;
use clap::Parser;
use tokio::signal::unix::{SignalKind, signal};

#[derive(Parser)]
struct Args {
    /// First shard of the trunk's GGUF.
    #[arg(long)]
    model: PathBuf,
    /// GGUF of the MTP head.
    #[arg(long)]
    mtp: PathBuf,
    #[arg(long, default_value = "127.0.0.1:18088")]
    listen: String,
    #[arg(long, default_value = "NemoChonk-Nano-95B-A7B-Preview")]
    name: String,
    /// Positions of each session.
    #[arg(long, default_value_t = 131_072)]
    context: usize,
    /// Requests served at once.
    #[arg(long, default_value_t = MAX_BATCH, value_parser = sessions)]
    sessions: usize,
    /// Host memory for the states of earlier prompts; 0 keeps none.
    #[arg(long, default_value_t = 8192)]
    cache_mib: usize,
}

fn sessions(text: &str) -> Result<usize, String> {
    match text.parse() {
        Ok(n) if (1..=MAX_BATCH).contains(&n) => Ok(n),
        _ => Err(format!("must be from 1 to {MAX_BATCH}")),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    // Taken first: a used port fails before the model loads.
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    let tokenizer = Arc::new(Tokenizer::from_gguf_path(&args.model)?);
    let constraints = Constraints::new(&tokenizer)?;
    let (trunk, mtp) = (GgufFiles::open(&args.model)?, GgufFiles::open(&args.mtp)?);
    let engine = Engine::load(&trunk, Some(&mtp), Some(args.context))?;
    let context = engine.max_context();
    let model = NemoChonk::new(engine, Arc::clone(&tokenizer))?;
    let mut scheduler = Scheduler::new(model, args.sessions, args.cache_mib << 20)?;
    let (requests, queue) = channel();
    let worker = std::thread::spawn(move || scheduler.run(&queue));
    let app = router(App { name: args.name, context, tokenizer, constraints, requests });
    let mut term = signal(SignalKind::terminate())?;
    eprintln!("listening on http://{}", args.listen);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = term.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
        })
        .await?;
    // The app and its sender are gone, so the worker ends after its requests.
    worker.join().map_err(|_| "the model thread panicked")?;
    Ok(())
}
