use reqwest::NoProxy;
use reqwest::Proxy;
use std::env;
use std::net::IpAddr;

pub const CODEX_PROXY_ENV_VAR: &str = "CODEX_PROXY";

#[derive(Debug, thiserror::Error)]
#[error("invalid proxy URL in {CODEX_PROXY_ENV_VAR}: {value}")]
pub struct InvalidExplicitProxyUrl {
    pub value: String,
    #[source]
    pub source: reqwest::Error,
}

pub fn normalize_proxy_url(proxy_url: &str) -> String {
    let trimmed = proxy_url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return trimmed.to_string();
    };
    let normalized_scheme = if scheme.eq_ignore_ascii_case("sock5") {
        "socks5"
    } else if scheme.eq_ignore_ascii_case("sock5h") {
        "socks5h"
    } else {
        scheme
    };
    format!("{normalized_scheme}://{rest}")
}

pub fn apply_explicit_proxy_override(
    builder: reqwest::ClientBuilder,
) -> Result<reqwest::ClientBuilder, InvalidExplicitProxyUrl> {
    let Some(proxy_url) = explicit_proxy_url_from_env() else {
        return Ok(builder);
    };
    validate_proxy_url(&proxy_url).map_err(|source| InvalidExplicitProxyUrl {
        value: proxy_url.clone(),
        source,
    })?;
    Ok(builder.proxy(explicit_proxy(&proxy_url)))
}

fn explicit_proxy_url_from_env() -> Option<String> {
    let proxy_url = env::var(CODEX_PROXY_ENV_VAR).ok()?;
    let normalized = normalize_proxy_url(&proxy_url);
    if normalized.is_empty() {
        None
    } else {
        Some(normalized)
    }
}

fn validate_proxy_url(proxy_url: &str) -> Result<(), reqwest::Error> {
    let _ = Proxy::all(proxy_url)?;
    Ok(())
}

fn explicit_proxy(proxy_url: &str) -> Proxy {
    let proxy_url = proxy_url.to_string();
    Proxy::custom(move |url| {
        let host = url.host_str()?;
        if is_loopback_host(host) {
            None
        } else {
            Some(proxy_url.clone())
        }
    })
    .no_proxy(NoProxy::from_env())
}

fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::is_loopback_host;
    use super::normalize_proxy_url;
    use pretty_assertions::assert_eq;

    #[test]
    fn normalize_proxy_url_accepts_sock5_alias() {
        assert_eq!(
            normalize_proxy_url("sock5://127.0.0.1:1080"),
            "socks5://127.0.0.1:1080"
        );
        assert_eq!(
            normalize_proxy_url("SOCK5H://127.0.0.1:1080"),
            "socks5h://127.0.0.1:1080"
        );
    }

    #[test]
    fn normalize_proxy_url_preserves_supported_schemes() {
        assert_eq!(
            normalize_proxy_url("http://proxy.example.com:3128"),
            "http://proxy.example.com:3128"
        );
        assert_eq!(
            normalize_proxy_url("socks5://proxy.example.com:1080"),
            "socks5://proxy.example.com:1080"
        );
    }

    #[test]
    fn loopback_hosts_bypass_explicit_proxy() {
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("::1"));
        assert!(!is_loopback_host("example.com"));
        assert!(!is_loopback_host("10.0.0.7"));
    }
}
