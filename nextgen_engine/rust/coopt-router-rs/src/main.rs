use std::{
    env, fs,
    io::{self, Read},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let (mut input, mut output) = (None, None);
    while let Some(arg) = args.next() {
        if arg == "--describe" {
            println!("{}", coopt_router_rs::describe());
            return Ok(());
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
    let req = serde_json::from_slice(&buf)?;
    let data = coopt_router_rs::route(req)?;
    if let Some(path) = output {
        fs::write(path, data.to_string())?
    } else {
        println!("{data}")
    }
    Ok(())
}
