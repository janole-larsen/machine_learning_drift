from typing import List, Dict
from sentence_transformers import SentenceTransformer, util


def embedding_drift_demo(
    prompts: List[Dict[str, str]],
    baseline_id: str = "baseline",
) -> None:
    """
    Embedding-Drift Evaluation mit Labels.
    """

    # Sentence-Embedding-Modell laden (klein & schnell)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Prüfen, dass der Baseline-Prompt existiert
    ids = [p["id"] for p in prompts]
    if baseline_id not in ids:
        raise ValueError(f"baseline_id={baseline_id!r} nicht in Prompt-IDs {ids!r} enthalten.")

    # Embeddings pro Prompt-ID berechnen
    embeddings = {}
    set_labels = {}
    texts = {}

    for p in prompts:
        pid = p["id"]
        text = p["text"]
        set_label = p.get("set_label", "unknown")

        emb = model.encode(text, convert_to_tensor=True)
        embeddings[pid] = emb
        set_labels[pid] = set_label
        texts[pid] = text

    # Cosine Similarities zum Baseline-Prompt
    baseline_emb = embeddings[baseline_id]
    similarities = {
        pid: float(util.cos_sim(baseline_emb, emb).item())
        for pid, emb in embeddings.items()
    }

    # Ausgabe: Similarities pro Prompt inkl. Set-Label
    print("\nEmbedding Similarities to baseline prompt:")
    print(f"{'id':18s} {'set':6s} {'cos_sim':>8s}  text")
    print("-" * 70)
    for pid in ids:
        sim = similarities[pid]
        s_label = set_labels[pid]
        txt = texts[pid]
        print(f"{pid:18s} {s_label:6s} {sim:8.4f}  {txt}")

    # Durchschnittliche Similarity pro Set (z.B. t1 vs. t2)
    set_to_sims: Dict[str, List[float]] = {}
    for pid, sim in similarities.items():
        s_label = set_labels[pid]
        set_to_sims.setdefault(s_label, []).append(sim)

    print("\nAverage similarity to baseline per set_label:")
    for s_label, sims in set_to_sims.items():
        mean_sim = sum(sims) / len(sims)
        print(f"set {s_label:6s}: {mean_sim:.4f}")