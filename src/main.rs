use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: inferrs <model.gguf> --tensors");
        eprintln!("       inferrs generate <model.gguf> --prompt <text> [-n N]");
        return ExitCode::FAILURE;
    }
    eprintln!("not implemented yet");
    ExitCode::FAILURE
}
