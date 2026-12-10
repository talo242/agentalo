//! OpenRouter browser sign-in: OAuth PKCE with a loopback callback on
//! 127.0.0.1. The returned key is handed back to the caller; nothing here
//! stores it or puts it in argv or the environment.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use rand::RngCore;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const AUTH_URL: &str = "https://openrouter.ai/auth";
const EXCHANGE_URL: &str = "https://openrouter.ai/api/v1/auth/keys";
const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const CONNECTION_READ_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_REQUEST: usize = 8 * 1024;

#[derive(Debug)]
enum Callback {
    Code(String),
    NotOurs,
    Failed(String),
}

fn random_token() -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

fn challenge_for(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

fn auth_url(port: u16, challenge: &str, state: &str) -> String {
    let mut u = url::Url::parse(AUTH_URL).expect("valid constant");
    u.query_pairs_mut()
        .append_pair("callback_url", &format!("http://localhost:{port}/callback"))
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("key_label", "agentalo")
        .append_pair("state", state);
    u.into()
}

fn parse_callback(target: &str, state: &str) -> Callback {
    let Ok(u) = url::Url::parse(&format!("http://localhost{target}")) else {
        return Callback::NotOurs;
    };
    if u.path() != "/callback" {
        return Callback::NotOurs;
    }
    let q: std::collections::HashMap<_, _> = u.query_pairs().into_owned().collect();
    let Some(code) = q.get("code").filter(|c| !c.is_empty()) else {
        // OpenRouter omits state when the user denies access.
        return Callback::Failed("sign-in was cancelled or denied in the browser".into());
    };
    if q.get("state").map(String::as_str) != Some(state) {
        return Callback::Failed(
            "state mismatch; the sign-in response did not match this request".into(),
        );
    }
    Callback::Code(code.clone())
}

async fn respond(stream: &mut tokio::net::TcpStream, status: &str, body: &str) {
    let msg = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(msg.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// Read the request head (up to 8 KiB) and return the target of the request line.
async fn read_target(stream: &mut tokio::net::TcpStream) -> Option<String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") && buf.len() < MAX_REQUEST {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let text = String::from_utf8_lossy(&buf);
    let mut parts = text.lines().next()?.split_whitespace();
    if parts.next()? != "GET" {
        return None;
    }
    parts.next().map(str::to_string)
}

async fn wait_for_callback(
    listener: TcpListener,
    state: &str,
    timeout: Duration,
) -> Result<String> {
    let accept_loop = async {
        loop {
            let (mut stream, _) = listener
                .accept()
                .await
                .context("accepting callback connection")?;
            // A browser may open a connection and send nothing; don't let it
            // block the real callback behind it.
            let target = tokio::time::timeout(CONNECTION_READ_TIMEOUT, read_target(&mut stream))
                .await
                .ok()
                .flatten();
            let cb = match target {
                Some(t) => parse_callback(&t, state),
                None => Callback::NotOurs,
            };
            match cb {
                Callback::NotOurs => respond(&mut stream, "404 Not Found", "Not found").await,
                Callback::Code(code) => {
                    respond(
                        &mut stream,
                        "200 OK",
                        "<!doctype html><html><body><p>Signed in to agentalo. You can close this tab.</p></body></html>",
                    )
                    .await;
                    return Ok(code);
                }
                Callback::Failed(msg) => {
                    respond(&mut stream, "400 Bad Request", &msg).await;
                    bail!("sign-in failed: {msg}");
                }
            }
        }
    };
    match tokio::time::timeout(timeout, accept_loop).await {
        Ok(r) => r,
        Err(_) => bail!("sign-in timed out after 5 minutes; run login again"),
    }
}

async fn exchange(code: &str, verifier: &str) -> Result<String> {
    let resp = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .context("building HTTP client")?
        .post(EXCHANGE_URL)
        .json(&serde_json::json!({
            "code": code,
            "code_verifier": verifier,
            "code_challenge_method": "S256",
        }))
        .send()
        .await
        .context("contacting OpenRouter")?;
    let status = resp.status();
    let text = resp.text().await.context("reading OpenRouter response")?;
    if !status.is_success() {
        bail!("OpenRouter key exchange failed ({status}): {text}");
    }
    let v: serde_json::Value =
        serde_json::from_str(&text).context("parsing OpenRouter response")?;
    v["key"]
        .as_str()
        .map(str::to_string)
        .context("OpenRouter response had no key")
}

/// Run the whole browser sign-in and return the new API key.
pub async fn login(status: impl Fn(String)) -> Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("binding callback listener")?;
    let port = listener.local_addr()?.port();
    let verifier = random_token();
    let state = random_token();
    let url = auth_url(port, &challenge_for(&verifier), &state);
    status("Opening your browser…".into());
    status(format!("If it didn't open: {url}"));
    let _ = std::process::Command::new("open")
        .arg(&url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    let code = wait_for_callback(listener, &state, LOGIN_TIMEOUT).await?;
    exchange(&code, &verifier).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn challenge_is_base64url_sha256_without_padding() {
        // Checked against Python's hashlib and openssl.
        assert_eq!(
            challenge_for("dBjftJeZ4CVP-mJ92IZnWOyS6hhJ8XzTHI8xbjyIwSM"),
            "VC9FxlOns0Tn5Aqe2YURo273n9GhGsFyKbtKXQLfqBU"
        );
    }

    #[test]
    fn auth_url_has_all_params() {
        let u = url::Url::parse(&auth_url(51423, "CH", "ST")).unwrap();
        let q: std::collections::HashMap<_, _> = u.query_pairs().into_owned().collect();
        assert_eq!(
            u.as_str().split('?').next(),
            Some("https://openrouter.ai/auth")
        );
        assert_eq!(q["callback_url"], "http://localhost:51423/callback");
        assert_eq!(q["code_challenge"], "CH");
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(q["key_label"], "agentalo");
        assert_eq!(q["state"], "ST");
    }

    #[test]
    fn parse_callback_cases() {
        assert!(
            matches!(parse_callback("/callback?code=abc&state=ST", "ST"), Callback::Code(c) if c == "abc")
        );
        assert!(matches!(
            parse_callback("/favicon.ico", "ST"),
            Callback::NotOurs
        ));
        assert!(matches!(
            parse_callback("/callback?code=abc&state=XX", "ST"),
            Callback::Failed(_)
        ));
        assert!(matches!(
            parse_callback("/callback?state=ST", "ST"),
            Callback::Failed(_)
        ));
    }

    #[test]
    fn parse_callback_denial_reports_cancelled_not_state_mismatch() {
        for target in ["/callback", "/callback?error=access_denied"] {
            match parse_callback(target, "ST") {
                Callback::Failed(m) => assert!(m.contains("cancelled or denied"), "{target}: {m}"),
                other => panic!("{target}: {other:?}"),
            }
        }
        match parse_callback("/callback?code=abc&state=XX", "ST") {
            Callback::Failed(m) => assert!(m.contains("state mismatch"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn wait_for_callback_ignores_other_paths_then_returns_code() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let task =
            tokio::spawn(
                async move { wait_for_callback(listener, "ST", Duration::from_secs(5)).await },
            );
        let base = format!("http://127.0.0.1:{port}");
        assert_eq!(
            reqwest::get(format!("{base}/favicon.ico"))
                .await
                .unwrap()
                .status(),
            404
        );
        let ok = reqwest::get(format!("{base}/callback?code=abc&state=ST"))
            .await
            .unwrap();
        assert_eq!(ok.status(), 200);
        assert_eq!(task.await.unwrap().unwrap(), "abc");
    }

    #[tokio::test]
    async fn wait_for_callback_times_out() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let err = wait_for_callback(listener, "ST", Duration::from_millis(50))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("timed out"));
    }

    #[tokio::test]
    async fn wait_for_callback_survives_silent_connection() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = tokio::spawn(async move {
            wait_for_callback(listener, "ST", Duration::from_secs(10)).await
        });
        // A browser preconnect: open, send nothing, stay open.
        let _silent = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let ok = reqwest::get(format!(
            "http://127.0.0.1:{port}/callback?code=abc&state=ST"
        ))
        .await
        .unwrap();
        assert_eq!(ok.status(), 200);
        assert_eq!(task.await.unwrap().unwrap(), "abc");
    }
}
