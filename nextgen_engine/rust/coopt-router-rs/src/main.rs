use std::{
    env, fs,
    io::{self, Read},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let (mut input, mut output) = (None, None);
    let mut inspect = false;
    while let Some(arg) = args.next() {
        if arg == "--describe" {
            println!("{}", coopt_router_rs::describe());
            return Ok(());
        }
        if arg == "--inspect" {
            inspect = true;
            continue;
        }
        let path = args.next().ok_or("missing path")?;
        if arg == "--input" {
            input = Some(path)
        } else if arg == "--output" {
            output = Some(path)
        } else {
            return Err("unknown option".into());
        }
    }
    let mut buf = vec![];
    if let Some(path) = input {
        buf = fs::read(path)?
    } else {
        io::stdin().read_to_end(&mut buf)?;
    }
    let start = std::time::Instant::now();
    let req = serde_json::from_slice(&buf)?;
    let parse = start.elapsed().as_secs_f64() * 1000.;
    let data = if inspect {
        coopt_router_rs::inspect(req)
    } else {
        let mut result = coopt_router_rs::route(req)?;
        result["result"]["metrics"]["rust_parse_ms"] = parse.into();
        result
    };
    if let Some(path) = output {
        fs::write(path, data.to_string())?
    } else {
        println!("{data}")
    }
    Ok(())
}
