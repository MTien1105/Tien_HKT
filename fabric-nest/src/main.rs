use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use fabric_nest::io::{read_problem, read_solution, write_solution};
use fabric_nest::solver::{solve_problem, SolveConfig};
use fabric_nest::verifier::verify_solution;
use fabric_nest::DEFAULT_TIME_LIMIT_SECS;

#[derive(Debug, PartialEq)]
enum Mode {
    SingleFile { input: PathBuf, output: PathBuf },
    Directory { in_dir: PathBuf, out_dir: PathBuf },
}

#[derive(Debug, PartialEq)]
struct CliArgs {
    mode: Mode,
    time_limit: f64,
    threads: Option<usize>,
    verify_only: bool,
    seed: Option<u64>,
}

const HELP_TEXT: &str = "\
fabric-nest — Offline 2D fabric cutting layout solver

USAGE:
    fabric-nest [OPTIONS] <input.json> <output.json>
    fabric-nest [OPTIONS] --dir <in_dir> <out_dir>

OPTIONS:
    --dir <in_dir> <out_dir>    Process all .json files in a directory
    --time-limit <seconds>      Soft time limit per test in seconds [default: 105]
    --threads <N>               Number of worker threads [default: all logical cores]
    --verify-only               Verify existing output JSON against input JSON
    --seed <u64>                Fixed RNG seed for reproducible runs
    -h, --help                  Print this help message
    -V, --version               Print version
";

fn parse_args<I>(args: I) -> Result<Option<CliArgs>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut positionals: Vec<String> = Vec::new();
    let mut dir_mode: Option<(PathBuf, PathBuf)> = None;
    let mut time_limit = DEFAULT_TIME_LIMIT_SECS;
    let mut threads: Option<usize> = None;
    let mut verify_only = false;
    let mut seed: Option<u64> = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP_TEXT}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("fabric-nest {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--dir" => {
                let in_dir = iter
                    .next()
                    .ok_or_else(|| "--dir requires <in_dir> <out_dir>".to_string())?;
                let out_dir = iter
                    .next()
                    .ok_or_else(|| "--dir requires <in_dir> <out_dir>".to_string())?;
                dir_mode = Some((PathBuf::from(in_dir), PathBuf::from(out_dir)));
            }
            "--time-limit" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--time-limit requires a number".to_string())?;
                let parsed: f64 = val
                    .parse()
                    .map_err(|_| format!("invalid --time-limit value: {val}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!("--time-limit must be positive: {val}"));
                }
                time_limit = parsed;
            }
            "--threads" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--threads requires a positive integer".to_string())?;
                let parsed: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {val}"))?;
                if parsed == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                threads = Some(parsed);
            }
            "--verify-only" => {
                verify_only = true;
            }
            "--seed" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--seed requires a u64 integer".to_string())?;
                let parsed: u64 = val
                    .parse()
                    .map_err(|_| format!("invalid --seed value: {val}"))?;
                seed = Some(parsed);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            pos => positionals.push(pos.to_string()),
        }
    }

    let mode = match (dir_mode, positionals.len()) {
        (Some((in_dir, out_dir)), 0) => Mode::Directory { in_dir, out_dir },
        (Some(_), _) => {
            return Err("cannot combine --dir with positional <input.json> <output.json>".into())
        }
        (None, 2) => Mode::SingleFile {
            input: PathBuf::from(&positionals[0]),
            output: PathBuf::from(&positionals[1]),
        },
        (None, _) => {
            return Err(
                "expected <input.json> <output.json> or --dir <in_dir> <out_dir> (use --help)"
                    .into(),
            )
        }
    };

    Ok(Some(CliArgs {
        mode,
        time_limit,
        threads,
        verify_only,
        seed,
    }))
}

fn main() -> ExitCode {
    let cli = match parse_args(env::args()) {
        Ok(Some(cli)) => cli,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    if let Some(n) = cli.threads {
        if let Err(err) = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
        {
            eprintln!("error: failed to configure thread pool: {err}");
            return ExitCode::FAILURE;
        }
    }

    if cli.verify_only {
        return run_verify_mode(&cli.mode);
    }

    let cfg = SolveConfig {
        time_limit_secs: cli.time_limit,
        seed: cli.seed.unwrap_or(2026_1211),
    };
    run_solve_mode(&cli.mode, &cfg)
}

fn solve_one(input: &Path, output: &Path, cfg: &SolveConfig) -> bool {
    let prob = match read_problem(input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error reading {}: {e}", input.display());
            return false;
        }
    };
    let outcome = solve_problem(&prob, cfg);
    if let Err(e) = write_solution(output, &outcome.solution) {
        eprintln!("error writing {}: {e}", output.display());
        return false;
    }
    println!(
        "SOLVED {} -> {} | n={} (s1={}, ub={}) | WA={:.2} | util={:.4} | time={:.2}s",
        input.display(),
        output.display(),
        outcome.n,
        outcome.n_stage1,
        outcome.n_max_strict,
        outcome.waste_area,
        outcome.utilization,
        outcome.elapsed_secs
    );
    true
}

/// Processes single file or directory (sequentially per file so each test gets all `--threads` and `--time-limit`).
fn run_solve_mode(mode: &Mode, cfg: &SolveConfig) -> ExitCode {
    match mode {
        Mode::SingleFile { input, output } => {
            if solve_one(input, output, cfg) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Mode::Directory { in_dir, out_dir } => {
            let files = match collect_json_files(in_dir) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = fs::create_dir_all(out_dir) {
                eprintln!("error creating {}: {e}", out_dir.display());
                return ExitCode::FAILURE;
            }
            let mut ok_all = true;
            for in_path in files {
                let out_path = out_dir.join(in_path.file_name().unwrap());
                if !solve_one(&in_path, &out_path, cfg) {
                    ok_all = false;
                }
            }
            if ok_all {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

fn collect_json_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    Ok(files)
}

fn verify_one(input: &Path, output: &Path) -> bool {
    let prob = match read_problem(input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("INVALID {}: {e}", input.display());
            return false;
        }
    };
    let sol = match read_solution(output) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("INVALID {}: {e}", output.display());
            return false;
        }
    };
    let rep = verify_solution(&prob, &sol);
    if rep.valid {
        println!(
            "VALID {} | n={} | WA={:.2} | util={:.4}",
            output.display(),
            rep.n,
            rep.waste_area,
            rep.utilization
        );
        true
    } else {
        eprintln!(
            "INVALID {} ({} errors): {}",
            output.display(),
            rep.errors.len(),
            rep.errors.first().map(|s| s.as_str()).unwrap_or("")
        );
        false
    }
}

fn run_verify_mode(mode: &Mode) -> ExitCode {
    match mode {
        Mode::SingleFile { input, output } => {
            if verify_one(input, output) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Mode::Directory { in_dir, out_dir } => {
            let files = match collect_json_files(in_dir) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut ok_all = true;
            for in_path in files {
                let out_path = out_dir.join(in_path.file_name().unwrap());
                if !verify_one(&in_path, &out_path) {
                    ok_all = false;
                }
            }
            if ok_all {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_single_file_with_flags() {
        let cli = parse_args(to_args(&[
            "fabric-nest",
            "--time-limit",
            "90",
            "--threads",
            "16",
            "--seed",
            "42",
            "--verify-only",
            "in.json",
            "out.json",
        ]))
        .unwrap()
        .unwrap();

        assert_eq!(
            cli,
            CliArgs {
                mode: Mode::SingleFile {
                    input: PathBuf::from("in.json"),
                    output: PathBuf::from("out.json"),
                },
                time_limit: 90.0,
                threads: Some(16),
                verify_only: true,
                seed: Some(42),
            }
        );
    }

    #[test]
    fn parses_dir_mode() {
        let cli = parse_args(to_args(&["fabric-nest", "--dir", "train", "out"]))
            .unwrap()
            .unwrap();

        assert_eq!(
            cli,
            CliArgs {
                mode: Mode::Directory {
                    in_dir: PathBuf::from("train"),
                    out_dir: PathBuf::from("out"),
                },
                time_limit: DEFAULT_TIME_LIMIT_SECS,
                threads: None,
                verify_only: false,
                seed: None,
            }
        );
    }

    #[test]
    fn rejects_invalid_combinations() {
        assert!(parse_args(to_args(&["fabric-nest"])).is_err());
        assert!(parse_args(to_args(&["fabric-nest", "--threads", "0", "a", "b"])).is_err());
        assert!(parse_args(to_args(&["fabric-nest", "--dir", "a", "b", "c"])).is_err());
    }
}
