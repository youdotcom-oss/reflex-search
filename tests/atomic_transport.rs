#![cfg(feature = "runtime")]
use reflex_search::runtime::{
    ExecuteContext, ExecuteRequest, ExecuteResponse, ReflexRuntime, RuntimeConfig,
};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

async fn run(codes: &'static [u16], cap: usize, extract_source: Option<&str>) -> ExecuteResponse {
    run_with_first_body(codes, cap, extract_source, None).await
}

async fn run_with_first_body(
    codes: &'static [u16],
    cap: usize,
    extract_source: Option<&str>,
    first_body: Option<&'static str>,
) -> ExecuteResponse {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let mut n = 0;
        while let Ok((mut conn, _)) = socket.accept().await {
            let mut buf = [0; 8192];
            conn.read_exact(&mut buf[..1]).await.unwrap();
            let _ = conn.read(&mut buf[1..]).await.unwrap();
            let status = codes.get(n).copied().unwrap_or(200);
            let default = r#"{"results":{"web":[],"knowledge":[{"type":"people","data":{"rows":[{"name":"Example"}],"total_rows":1,"truncated":false},"attribution":["Example publisher"]}]},"contents":{"full_page":{"markdown":"cached"}}}"#;
            let body = if n == 0 {
                first_body.unwrap_or(default)
            } else {
                default
            };
            n += 1;
            let hdr = if (200..300).contains(&status) {
                "X-YDC-Usage: {\"v\":1,\"usage\":[{\"sku\":\"search\",\"count\":1}]}\r\n"
            } else {
                ""
            };
            conn.write_all(format!("HTTP/1.1 {status} result\r\n{hdr}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
        }
    });
    let rt = ReflexRuntime::with_engine(
        RuntimeConfig {
            disable_s1: true,
            search_url: url.clone(),
            extract_url: url,
            default_api_key: Some("fixture".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let mut req = if let Some(source) = extract_source {
        ExecuteRequest::new(
            "you-extract",
            json!({"requests":[{"url":"https://example.org/p","document_intent":"current stock","extraction_source":source}]}),
        )
    } else {
        ExecuteRequest::new(
            "you-search",
            json!({"query":"\"exact segment\" sales","intent":"Find revenue","knowledge":{"mode":"off"}}),
        )
    };
    if codes == [200] {
        req.args["knowledge"] = json!({"mode":"pro"});
    }
    req.context = Some(ExecuteContext {
        max_search_requests: Some(cap),
        debug_exchanges: true,
        ..Default::default()
    });
    let result = rt.execute(req).await;
    task.abort();
    result
}

#[test]
fn misspelled_credentials_are_not_treated_as_omitted() {
    let request = json!({"tool":"you-search", "args":{}, "auth":{"apiKey":"caller-key"}});
    assert!(serde_json::from_value::<ExecuteRequest>(request).is_err());
}

#[tokio::test]
async fn invalid_caller_credentials_never_use_the_runtime_key() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rt = ReflexRuntime::with_engine(
        RuntimeConfig {
            disable_s1: true,
            search_url: format!("http://{}", listener.local_addr().unwrap()),
            default_api_key: Some("host-key".into()),
            timeout_ms: 1000,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    for auth in [
        json!(" "),
        json!({"api_key":""}),
        json!({"bearer":" "}),
        json!({"headers":{"Authorization":"Bearer invalid\nvalue"}}),
        json!({"headers":{"x-api-key":" "}}),
    ] {
        let mut req = ExecuteRequest::new(
            "you-search",
            json!({"query":"CPI", "intent":"Find inflation"}),
        );
        req.auth = Some(serde_json::from_value(auth).unwrap());
        let result = rt.execute(req).await;
        assert!(result.is_error);
        assert_eq!(result.telemetry.searches_used, 0);
        assert!(!result.content[0].contains("host-key"));
    }
}

#[tokio::test]
async fn data_only_pro_card_preserves_citation_attribution() {
    let r = run(&[200], 1, None).await;
    assert_eq!(r.telemetry.citations.len(), 1);
    assert_eq!(r.telemetry.citations[0].attribution, ["Example publisher"]);
}
#[tokio::test]
async fn max_search_requests_one_bounds_transport_retries() {
    let r = run(&[429, 200], 1, None).await;
    assert!(r.is_error);
    assert_eq!(r.telemetry.searches_used, 1);
    assert_eq!(r.telemetry.exchanges.unwrap()[0].status_code, Some(429));
}
#[test]
fn unknown_search_limits_cannot_disable_the_cap() {
    for field in ["max_branches", "max_search_request"] {
        assert!(serde_json::from_value::<ExecuteContext>(json!({field: 0})).is_err());
    }
}

#[tokio::test]
async fn malformed_search_is_not_retried_as_an_empty_result() {
    for body in [
        r#"{"results":null}"#,
        r#"{"results":{}}"#,
        r#"{"results":{"other":[]}}"#,
        r#"{"results":{"web":[],"knowledge":null}}"#,
    ] {
        let r = run_with_first_body(&[200, 200], 2, None, Some(body)).await;
        assert!(r.is_error, "accepted {body}");
        assert_eq!(r.telemetry.searches_used, 1, "retried {body}");
        assert_eq!(
            r.meta.unwrap()["you/usage"]["billed"]["usage"][0]["count"],
            1
        );
    }
}

#[tokio::test]
async fn known_empty_collections_allow_retry_without_leaking_disabled_knowledge() {
    let r = run_with_first_body(
        &[200, 200],
        2,
        None,
        Some(r#"{"results":{"knowledge":[]}}"#),
    )
    .await;
    assert!(!r.is_error, "{:?}", r.content);
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(r.telemetry.citations.len(), 0);
    assert_eq!(r.structured_content.unwrap()["evidence"], json!([]));
}

#[tokio::test]
async fn quoted_retry_shares_transport_budget() {
    let r = run(&[502, 200, 403], 2, None).await;
    assert!(!r.is_error);
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(r.telemetry.exchanges.unwrap().len(), 2);
    assert!(r.telemetry.citations.is_empty());
}
#[tokio::test]
async fn failed_relaxed_retry_preserves_primary_usage() {
    let r = run(&[200, 403], 2, None).await;
    assert_eq!(r.telemetry.answered_searches, 1);
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(
        r.meta.unwrap()["you/usage"]["billed"]["usage"][0]["count"],
        1
    );
}
#[tokio::test]
async fn only_blend_retries_a_timeout_against_cache() {
    let r = run(&[408, 200], 2, Some("blend")).await;
    assert_eq!(r.telemetry.extract_urls_used, 1);
    let exchanges = r.telemetry.exchanges.unwrap();
    assert_eq!(exchanges.len(), 2);
    assert_eq!(exchanges[1].request_body["extraction_source"], "cache");
    let r = run(&[504, 200], 2, Some("fetch")).await;
    assert_eq!(r.telemetry.exchanges.unwrap().len(), 1);
    assert_eq!(r.telemetry.extract_urls_used, 0);
}
