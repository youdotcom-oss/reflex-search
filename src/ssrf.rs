//! SSRF guard rejecting private, loopback, link-local, reserved, and non-HTTP(S) URLs.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use url::{Host, Url};

fn is_private_ipv4(ip: Ipv4Addr) -> bool {
    let [first, second, third, _] = ip.octets();
    first == 0
        || first == 10
        || first == 127
        || (first == 100 && (64..=127).contains(&second))
        || (first == 169 && second == 254)
        || (first == 172 && (16..=31).contains(&second))
        || (first == 192 && second == 168)
        || (first == 192 && second == 0 && third == 0)
        || (first == 192 && second == 0 && third == 2)
        || (first == 198 && (second == 18 || second == 19))
        || (first == 198 && second == 51 && third == 100)
        || (first == 203 && second == 0 && third == 113)
        || first >= 224
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() {
        return true;
    }
    if let Some(v4) = ip.to_ipv4_mapped()
        && is_private_ipv4(v4)
    {
        return true;
    }
    let seg0 = ip.segments()[0];
    // fc00::/7 (ULA) or fe80::/10 (link-local) or ff00::/8 (multicast)
    (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80 || (seg0 & 0xff00) == 0xff00
}

/// Validates that `val` is a public `http` or `https` URL.
pub fn assert_public_http_url(val: &str) -> Result<(), String> {
    let err_msg = || "URL must be a public http or https URL".to_string();
    let parsed = Url::parse(val.trim()).map_err(|_| err_msg())?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(err_msg());
    }
    let Some(host) = parsed.host() else {
        return Err(err_msg());
    };
    match host {
        Host::Ipv4(v4) => {
            if is_private_ipv4(v4) {
                return Err(err_msg());
            }
        }
        Host::Ipv6(v6) => {
            if is_blocked_ipv6(v6) {
                return Err(err_msg());
            }
        }
        Host::Domain(dom) => {
            let clean = dom.trim_end_matches('.').to_ascii_lowercase();
            if clean.is_empty() || clean == "localhost" || clean.ends_with(".localhost") {
                return Err(err_msg());
            }
            if let Ok(ip) = clean.parse::<IpAddr>() {
                match ip {
                    IpAddr::V4(v4) if is_private_ipv4(v4) => return Err(err_msg()),
                    IpAddr::V6(v6) if is_blocked_ipv6(v6) => return Err(err_msg()),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}
