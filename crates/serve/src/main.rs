//! Serves NemoChonk (a GGUF file) or Muse Glimmer (a directory) over the OpenAI
//! chat API.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;

use barekrnl_nemochonk::engine::{Engine, MAX_BATCH};
use barekrnl_nemochonk::gguf_files::GgufFiles;
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use barekrnl_glimmer::engine::Engine as GlimmerEngine;
use barekrnl_serve::chat::Chat;
use barekrnl_serve::glimmer::Glimmer;
use barekrnl_serve::glimmer_chat::{GlimmerChat, Tokens};
use barekrnl_serve::http::{App, router};
use barekrnl_serve::nemochonk::NemoChonk;
use barekrnl_serve::nemochonk_chat::NemoChonkChat;
use barekrnl_serve::schedule::{Model, Request, Scheduler};
use clap::Parser;
use tokio::signal::unix::{SignalKind, signal};

#[derive(Parser)]
struct Args {
    /// First shard of NemoChonk's GGUF, or Glimmer's model directory.
    #[arg(long)]
    model: PathBuf,
    /// NemoChonk's MTP head (GGUF), or Glimmer's drafter directory.
    #[arg(long, visible_alias = "draft")]
    mtp: PathBuf,
    #[arg(long, default_value = "127.0.0.1:18088")]
    listen: String,
    /// The name clients see; the model's own if not given.
    #[arg(long)]
    name: Option<String>,
    /// Positions of each session.
    #[arg(long, default_value_t = 131_072)]
    context: usize,
    /// Requests served at once; 8 for NemoChonk and 2 for Glimmer if not given.
    #[arg(long, value_parser = sessions)]
    sessions: Option<usize>,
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

/// Runs the scheduler of `model` on its own thread.
fn start<M: Model + Send + 'static>(
    model: M,
    args: &Args,
    sessions: usize,
) -> barekrnl_serve::schedule::Result<(Sender<Request>, JoinHandle<()>)>
where
    M::Session: Send,
    M::Saved: Send,
{
    let mut scheduler = Scheduler::new(model, args.sessions.unwrap_or(sessions), args.cache_mib << 20)?;
    let (requests, queue) = channel();
    Ok((requests, std::thread::spawn(move || scheduler.run(&queue))))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    // Taken first: a used port fails before the model loads.
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    let (name, context, chat, (requests, worker)): (&str, usize, Box<dyn Chat>, _) =
        if args.model.is_dir() {
            let tokens = Arc::new(Tokens::load(&args.model)?);
            let chat = Box::new(GlimmerChat::load(&args.model, Arc::clone(&tokens))?);
            let engine = GlimmerEngine::load(&args.model, Some(&args.mtp), args.context)?;
            let model = Glimmer::new(engine, tokens, args.context);
            ("Muse-Glimmer-1.5-30B", args.context, chat, start(model, &args, 2)?)
        } else {
            let tokenizer = Arc::new(Tokenizer::from_gguf_path(&args.model)?);
            let chat = Box::new(NemoChonkChat::new(Arc::clone(&tokenizer))?);
            let (trunk, mtp) = (GgufFiles::open(&args.model)?, GgufFiles::open(&args.mtp)?);
            let engine = Engine::load(&trunk, Some(&mtp), Some(args.context))?;
            let context = engine.max_context();
            let model = NemoChonk::new(engine, tokenizer)?;
            ("NemoChonk-Nano-95B-A7B-Preview", context, chat, start(model, &args, MAX_BATCH)?)
        };
    let name = args.name.clone().unwrap_or_else(|| name.into());
    let app = router(App { name, context, chat, requests });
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
