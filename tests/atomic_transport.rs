#![cfg(feature = "runtime")]
use reflex_search::runtime::{
    ExecuteContext, ExecuteRequest, ExecuteResponse, ReflexRuntime, RuntimeConfig,
};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

async fn run(codes: &'static [u16], cap: usize, extract: bool) -> ExecuteResponse {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let mut n = 0;
        while let Ok((mut conn, _)) = socket.accept().await {
            let mut buf = [0; 8192];
            conn.read_exact(&mut buf[..1]).await.unwrap();
            let _ = conn.read(&mut buf[1..]).await.unwrap();
            let status = codes.get(n).copied().unwrap_or(200);
            n += 1;
            let body = r#"{"results":{"web":[],"knowledge":[{"type":"people","data":{"rows":[{"name":"Example"}],"total_rows":1,"truncated":false},"attribution":["Example publisher"]}]},"contents":{"full_page":{"markdown":"cached"}}}"#;
            let hdr = if status == 200 {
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
    let mut req = if extract {
        ExecuteRequest::new(
            "you-extract",
            json!({"requests":[{"url":"https://example.org/p","document_intent":"current stock","extraction_source":"fetch"}]}),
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
        max_branches: Some(cap),
        debug_exchanges: true,
        ..Default::default()
    });
    let result = rt.execute(req).await;
    task.abort();
    result
}
#[tokio::test]
async fn data_only_pro_card_preserves_citation_attribution() {
    let r = run(&[200], 1, false).await;
    assert_eq!(r.telemetry.citations.len(), 1);
    assert_eq!(r.telemetry.citations[0].attribution, ["Example publisher"]);
}
#[tokio::test]
async fn max_branches_one_bounds_transport_retries() {
    let r = run(&[429, 200], 1, false).await;
    assert!(r.is_error);
    assert_eq!(r.telemetry.searches_used, 1);
    assert_eq!(r.telemetry.exchanges.unwrap()[0].status_code, Some(429));
}
#[tokio::test]
async fn quoted_retry_shares_transport_budget() {
    let r = run(&[502, 200, 403], 2, false).await;
    assert!(!r.is_error);
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(r.telemetry.exchanges.unwrap().len(), 2);
    assert!(r.telemetry.citations.is_empty());
}
#[tokio::test]
async fn failed_relaxed_retry_preserves_primary_usage() {
    let r = run(&[200, 403], 2, false).await;
    assert_eq!(r.telemetry.answered_searches, 1);
    assert_eq!(r.telemetry.searches_used, 2);
    assert_eq!(
        r.meta.unwrap()["you/usage"]["billed"]["usage"][0]["count"],
        1
    );
}
#[tokio::test]
async fn explicit_fetch_timeout_never_silently_returns_cache() {
    let r = run(&[504, 200], 2, true).await;
    assert_eq!(r.telemetry.exchanges.unwrap().len(), 1);
    assert_eq!(r.telemetry.extract_urls_used, 0);
}
