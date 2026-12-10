use std::{env, process::ExitCode};

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--describe") && args.next().is_none() {
        println!("{}", coopt_router_rs::describe());
        return ExitCode::SUCCESS;
    }
    eprintln!("Usage: coopt-router-rs --describe");
    ExitCode::from(2)
}
