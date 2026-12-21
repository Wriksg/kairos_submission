//! Retrospective collapse-severity and attribution wrapper around the validated
//! CasADi 3.8.2 gMAM solver (`omega_lab/03_casadi_gmam_instantons.py`; z-scaled
//! config: M=25, max_iter=500, sigma1=0.03426, sigma2=0.02284).
//!
//! SCOPE: Retrospective collapse-severity/attribution ONLY — NOT an early-warning
//! system. Direct IPOPT bypass testing confirmed that the barrier `V_j` coincides
//! with or lags the SMA collapse threshold signal rather than leading it.
//!
//! Transport: subprocess call to `omega_lab/gmam_single_cli.py` with a strict
//! single-line JSON stdout contract, because `03_casadi_gmam_instantons.py`
//! executes `omega_lab/01_jax_fractional_ude_real.py` at import time using a
//! CWD-relative path.
//!
//! The `ALREADY_COLLAPSED` shortcut is fixed as default production behavior and
//! is not bypassable through this module.

use pyo3::prelude::*;
use std::path::{Path, PathBuf};
use std::process::Command;

const ALLOWED_STATUSES: &[&str] = &[
    "Solve_Succeeded",
    "Solved_To_Acceptable_Level",
    "ALREADY_COLLAPSED",
];

#[pyclass(get_all)]
#[derive(Clone, Debug, PartialEq)]
pub struct InstantonResult {
    pub taluka_id: String,
    pub dekad: u8,
    pub year: i32,
    pub v: f64,
    pub iterations: usize,
    pub status: String,
}

fn resolve_repo_root() -> Result<PathBuf, String> {
    let root = match std::env::var("KAIROS_REPO_ROOT") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => std::env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?,
    };
    let cli = root.join("omega_lab").join("gmam_single_cli.py");
    if !cli.is_file() {
        return Err(format!(
            "gmam_single_cli.py not found at {} (run from repo root or set KAIROS_REPO_ROOT)",
            cli.display()
        ));
    }
    Ok(root)
}

fn extract_json_raw<'a>(json_line: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\":");
    let start = json_line
        .find(&needle)
        .ok_or_else(|| format!("missing JSON key '{key}' in stdout: {json_line}"))?
        + needle.len();
    let rest = json_line[start..].trim_start();
    if let Some(after_quote) = rest.strip_prefix('"') {
        let end = after_quote
            .find('"')
            .ok_or_else(|| format!("unterminated JSON string for key '{key}'"))?;
        Ok(&after_quote[..end])
    } else {
        let end = rest
            .find(|c: char| c == ',' || c == '}')
            .ok_or_else(|| format!("unterminated JSON value for key '{key}'"))?;
        Ok(rest[..end].trim())
    }
}

fn parse_single_line_json(stdout: &str) -> Result<InstantonResult, String> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err("empty stdout from gmam_single_cli.py".to_string());
    }
    if trimmed.lines().count() != 1 {
        return Err(format!(
            "expected exactly 1 JSON line on stdout, got {} lines: {trimmed}",
            trimmed.lines().count()
        ));
    }
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(format!("stdout is not a JSON object: {trimmed}"));
    }

    let taluka_id = extract_json_raw(trimmed, "taluka_id")?.to_string();
    let dekad: u8 = extract_json_raw(trimmed, "dekad")?
        .parse()
        .map_err(|e| format!("invalid 'dekad': {e}"))?;
    let year: i32 = extract_json_raw(trimmed, "year")?
        .parse()
        .map_err(|e| format!("invalid 'year': {e}"))?;
    let v: f64 = extract_json_raw(trimmed, "v")?
        .parse()
        .map_err(|e| format!("invalid 'v': {e}"))?;
    let iterations: usize = extract_json_raw(trimmed, "iterations")?
        .parse()
        .map_err(|e| format!("invalid 'iterations': {e}"))?;
    let status = extract_json_raw(trimmed, "status")?.to_string();

    if !v.is_finite() || v < 0.0 {
        return Err(format!("invalid quasi-potential barrier v={v}"));
    }
    if !ALLOWED_STATUSES.contains(&status.as_str()) {
        return Err(format!(
            "invalid status '{status}'; allowed: {ALLOWED_STATUSES:?}"
        ));
    }

    Ok(InstantonResult {
        taluka_id,
        dekad,
        year,
        v,
        iterations,
        status,
    })
}

pub fn solve_gmam_instanton_subprocess(
    python_bin: &str,
    taluka_id: &str,
    dekad: u8,
    year: i32,
) -> Result<InstantonResult, String> {
    if taluka_id.trim().is_empty() {
        return Err("taluka_id must not be empty".to_string());
    }
    if !(1..=36).contains(&dekad) {
        return Err(format!("dekad must be in 1..=36, got {dekad}"));
    }

    let repo_root = resolve_repo_root()?;
    let cli_path: PathBuf = Path::new("omega_lab").join("gmam_single_cli.py");

    let output = Command::new(python_bin)
        .current_dir(&repo_root)
        .arg(cli_path)
        .arg("--taluka")
        .arg(taluka_id)
        .arg("--dekad")
        .arg(dekad.to_string())
        .arg("--year")
        .arg(year.to_string())
        .output()
        .map_err(|e| format!("failed to spawn '{python_bin}': {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "gmam_single_cli.py exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("stdout was not valid UTF-8: {e}"))?;
    parse_single_line_json(&stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_json_contract() {
        let line = r#"{"taluka_id":"MH_LAT_06","dekad":16,"year":2015,"v":16.813,"iterations":132,"status":"Solve_Succeeded"}"#;
        let r = parse_single_line_json(line).unwrap();
        assert_eq!(r.taluka_id, "MH_LAT_06");
        assert_eq!(r.dekad, 16);
        assert_eq!(r.year, 2015);
        assert!((r.v - 16.813).abs() < 1e-9);
        assert_eq!(r.iterations, 132);
        assert_eq!(r.status, "Solve_Succeeded");
    }

    #[test]
    fn parses_already_collapsed_status() {
        let line = r#"{"taluka_id":"MH_LAT_06","dekad":20,"year":2015,"v":0.0,"iterations":0,"status":"ALREADY_COLLAPSED"}"#;
        let r = parse_single_line_json(line).unwrap();
        assert_eq!(r.status, "ALREADY_COLLAPSED");
        assert_eq!(r.iterations, 0);
        assert_eq!(r.v, 0.0);
    }

    #[test]
    fn rejects_disallowed_status() {
        let line = r#"{"taluka_id":"MH_LAT_06","dekad":16,"year":2015,"v":1.0,"iterations":5,"status":"ERR:Infeasible"}"#;
        assert!(parse_single_line_json(line).is_err());
    }
}
