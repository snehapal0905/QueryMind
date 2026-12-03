from app.rag.chunking import infer_metrics
from app.rag.retrieval import rrf


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    dense = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    sparse = [{"id": "b"}, {"id": "d"}, {"id": "a"}]
    fused = [d["id"] for d in rrf(dense, sparse)]
    assert fused[:2] == ["b", "a"] or fused[:2] == ["a", "b"]
    assert set(fused) == {"a", "b", "c", "d"}


def test_metric_layer_infers_revenue_with_discount():
    cols = [{"name": n, "semantic_type": "numeric"} for n in ("quantity", "unit_price", "discount")]
    cols.append({"name": "order_id", "semantic_type": "identifier"})
    metrics = {m["name"]: m["sql"] for m in infer_metrics("t", cols)}
    assert metrics["revenue"] == "SUM(quantity * unit_price * (1 - discount))"
    assert "average_order_value" in metrics


def test_retrieval_finds_relevant_columns(client, retail):
    hits = client.get(f"/api/datasets/{retail['id']}/knowledge/search",
                      params={"q": "which region has the most revenue"}).json()
    texts = " ".join(h["text"] for h in hits[:5])
    assert "region" in texts and "revenue" in texts.lower()
