"""Standalone TRACE Lite transaction risk engine (merged).

Dependencies: pandas, numpy, networkx, matplotlib.
Optional for use_ml=True: scikit-learn.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "transaction_id", "timestamp", "sender_account", "receiver_account", "amount"
]
ENGINE_VERSION = "trace-lite-grouped-rules-v2"
RULE_WEIGHTS = {
    "rule_amount": 28, "rule_night": 12, "rule_new_recipient": 18,
    "rule_transit": 42, "rule_burst": 20, "rule_fanout": 22, "rule_cycle": 26,
}
RULE_LABELS = {
    "rule_amount": "сумма заметно выше обычной",
    "rule_night": "перевод в ночное время",
    "rule_new_recipient": "первый перевод этому получателю",
    "rule_transit": "похоже на быстрый проброс средств",
    "rule_burst": "много исходящих переводов за короткое время",
    "rule_fanout": "веерная рассылка на много разных получателей за 24 ч",
    "rule_cycle": "кольцевой/возвратный перевод (A→B→A или цикл)",
}
RULE_MAX_GROUPS = (
    ("rule_burst", "rule_fanout"),   # related rapid-outflow patterns
    ("rule_transit", "rule_cycle"), # related network-path patterns
)
RULE_INDEPENDENT = ("rule_amount", "rule_night", "rule_new_recipient")


def classification_metrics(y_true: pd.Series, y_pred: pd.Series, positive_label: Any = 1) -> dict[str, Any]:
    """Return binary precision/recall/F1 only when an explicit reference label exists."""
    truth = pd.Series(y_true).reset_index(drop=True)
    predicted = pd.Series(y_pred).reset_index(drop=True).astype(bool)
    if len(truth) != len(predicted):
        raise ValueError("Эталонная разметка и прогноз должны иметь одинаковую длину")
    valid = truth.notna() & truth.astype(str).str.strip().ne("")
    truth, predicted = truth[valid].astype(str).str.strip(), predicted[valid]
    positive = truth.eq(str(positive_label))
    tp = int((positive & predicted).sum())
    fp = int((~positive & predicted).sum())
    fn = int((positive & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"rows_evaluated": int(len(truth)), "positive_label": str(positive_label),
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": precision, "recall": recall, "f1": f1}


def analyze_wallet_csv(wallet_df: pd.DataFrame, accounts_summary: pd.DataFrame,
                       bank_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Analyze an educational wallet CSV; never connects to a real blockchain."""
    if not isinstance(wallet_df, pd.DataFrame):
        raise TypeError("wallet_df должен быть pandas.DataFrame")
    required = ["wallet", "amount", "timestamp"]
    missing = [col for col in required if col not in wallet_df.columns]
    if missing:
        raise ValueError("В CSV кошельков нужны колонки: " + ", ".join(required) +
                         ". Нет: " + ", ".join(missing))
    x = wallet_df.copy()
    x["wallet"] = x["wallet"].fillna("").astype(str).str.strip()
    x["amount"] = pd.to_numeric(x["amount"], errors="coerce")
    x["timestamp"] = pd.to_datetime(x["timestamp"], errors="coerce", utc=True)
    x = x[x["wallet"].ne("") & x["amount"].notna() & x["timestamp"].notna()].copy()
    known_accounts = set(accounts_summary.get("account", pd.Series(dtype=str)).astype(str))
    matches: list[dict[str, Any]] = []
    if "account" in x.columns:
        x["account"] = x["account"].fillna("").astype(str).str.strip()
        for _, row in x[x["account"].isin(known_accounts)].iterrows():
            matches.append({"wallet": row["wallet"], "account": row["account"],
                            "amount": float(row["amount"]), "timestamp": row["timestamp"],
                            "match_type": "указанный счёт в учебном CSV"})
    if bank_df is not None:
        bank_required = {"sender_account", "receiver_account", "amount", "timestamp"}
        if bank_required.issubset(bank_df.columns):
            bank = bank_df[["sender_account", "receiver_account", "amount", "timestamp"]].copy()
            bank["amount"] = pd.to_numeric(bank["amount"], errors="coerce")
            bank["timestamp"] = pd.to_datetime(bank["timestamp"], errors="coerce", utc=True)
            bank = bank.dropna(subset=["amount", "timestamp"])
            bank["_amount_key"] = pd.to_numeric(bank["amount"], errors="coerce").astype("float64").round(2)
            wallet_timed = x[["wallet", "amount", "timestamp"]].copy()
            wallet_timed["_amount_key"] = pd.to_numeric(wallet_timed["amount"], errors="coerce").astype("float64").round(2)
            candidates = wallet_timed.merge(bank, on="_amount_key", suffixes=("_wallet", "_bank"))
            candidates = candidates[(candidates["timestamp_wallet"] - candidates["timestamp_bank"]).abs()
                                    <= pd.Timedelta(hours=24)]
            for item in candidates.itertuples(index=False):
                for account in (str(item.sender_account), str(item.receiver_account)):
                    if account in known_accounts:
                        matches.append({"wallet": item.wallet, "account": account,
                                        "amount": float(item.amount_wallet),
                                        "timestamp": item.timestamp_wallet,
                                        "match_type": "кандидат: совпали сумма и время (±24 ч); проверьте вручную"})
        wallet_cols = [c for c in bank_df.columns if c.lower() in
                       {"wallet", "wallet_address", "crypto_wallet", "blockchain_wallet"}]
        account_cols = [c for c in bank_df.columns if c.lower() in
                        {"account", "account_id", "bank_account", "sender_account", "receiver_account"}]
        for wallet_col in wallet_cols:
            for account_col in account_cols:
                lookup = bank_df[[wallet_col, account_col]].dropna().astype(str)
                lookup.columns = ["wallet", "account"]
                lookup["wallet"] = lookup["wallet"].str.strip()
                lookup["account"] = lookup["account"].str.strip()
                wallet_rows = x[["wallet", "amount", "timestamp"]].merge(lookup, on="wallet", how="inner")
                for row in wallet_rows.itertuples(index=False):
                    account = str(row.account)
                    if account in known_accounts:
                        matches.append({"wallet": row.wallet, "account": account,
                                        "amount": float(row.amount), "timestamp": row.timestamp,
                                        "match_type": "совпадение wallet в банковском CSV"})
    matches_df = pd.DataFrame(matches, columns=["wallet", "account", "amount", "timestamp", "match_type"])
    if not matches_df.empty:
        matches_df = matches_df.drop_duplicates(["wallet", "account", "amount", "timestamp", "match_type"])
    return {"wallet_rows_valid": int(len(x)), "wallets_count": int(x["wallet"].nunique()),
            "matched_count": int(len(matches_df)), "matches_df": matches_df,
            "unmatched_wallets": sorted(set(x["wallet"]) - set(matches_df.get("wallet", pd.Series(dtype=str))))}




def _detect_fanout(x: pd.DataFrame) -> pd.Series:
    """Собственное правило: веерная рассылка на >=3 разных получателей за 24 часа."""
    marked = pd.Series(False, index=x.index, dtype=bool)
    valid = x.loc[x["_timestamp"].notna()].sort_values(["_sender", "_timestamp"], kind="stable")
    window_ns = 24 * 60 * 60 * 1_000_000_000
    for _, group in valid.groupby("_sender", sort=False):
        indices = group.index.to_numpy()
        times = group["_timestamp"].astype("int64").to_numpy()
        receivers = group["_receiver"].to_numpy()
        left = 0
        for right in range(len(group)):
            while times[right] - times[left] > window_ns:
                left += 1
            unique_rec = len(set(receivers[left:right + 1]))
            if unique_rec >= 3 and (right - left + 1) >= 3:
                marked.loc[indices[left:right + 1]] = True
    return marked


def detect_label_column(df: pd.DataFrame) -> str | None:
    """Находит однозначную эталонную колонку разметки, если она есть в CSV."""
    candidates = ("is_fraud", "label", "fraud_label", "ground_truth", "target", "is_suspicious")
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def build_account_report(
    account: str,
    df_scored: pd.DataFrame,
    accounts_summary: pd.DataFrame,
    chains: list[list[str]],
) -> dict[str, Any]:
    """Готовит структурированный отчёт по счёту для UI и экспорта партнёром."""
    acc = str(account).strip()
    summary_row = accounts_summary[accounts_summary["account"].astype(str) == acc]
    summary = summary_row.iloc[0].to_dict() if not summary_row.empty else {
        "account": acc,
        "account_risk_score": 0,
        "tx_count": 0,
        "total_sent": 0.0,
        "total_received": 0.0,
        "outgoing_count": 0,
        "incoming_count": 0,
        "community_id": -1,
        "top_reasons": "",
    }
    outgoing = df_scored[df_scored["sender_account"].astype(str) == acc].copy()
    incoming = df_scored[df_scored["receiver_account"].astype(str) == acc].copy()
    related_chains = [c for c in chains if acc in c]
    reasons_series = pd.concat([outgoing.get("reasons", pd.Series(dtype=str)),
                                incoming.get("reasons", pd.Series(dtype=str))], ignore_index=True)
    top_reasons = [r for r in reasons_series.dropna().astype(str).tolist() if r != "явных сигналов риска нет"][:5]
    return {
        "account": acc,
        "summary": summary,
        "disclaimer": "Риск-скор является подсказкой для приоритета ручной проверки, а не обвинением.",
        "outgoing_tx": outgoing,
        "incoming_tx": incoming,
        "top_reasons": top_reasons,
        "community_id": int(summary.get("community_id", -1)),
        "chains": related_chains,
    }



def _detect_cycles(x: pd.DataFrame, graph: nx.DiGraph) -> tuple[pd.Series, list[list[str]]]:
    """Быстро находит короткие циклы (2–4 узла) и помечает участвующие переводы."""
    marked = pd.Series(False, index=x.index, dtype=bool)
    cycles: list[list[str]] = []
    if graph.number_of_nodes() == 0 or graph.number_of_nodes() > 200:
        return marked, cycles
    try:
        for steps, cyc in enumerate(nx.simple_cycles(graph)):
            if steps >= 500:
                break
            if 2 <= len(cyc) <= 4:
                cycles.append(list(cyc))
                if len(cycles) >= 15:
                    break
    except Exception:
        return marked, cycles

    cycle_edges = set()
    for cyc in cycles:
        for i in range(len(cyc)):
            cycle_edges.add((cyc[i], cyc[(i + 1) % len(cyc)]))
    if cycle_edges:
        pairs = list(zip(x["_sender"], x["_receiver"]))
        marked = pd.Series([pair in cycle_edges for pair in pairs], index=x.index, dtype=bool)
    return marked, cycles


def _detect_fanin_sinks(x: pd.DataFrame, min_senders: int = 3) -> list[dict[str, Any]]:
    """Находит счета-сборщики (fan-in), получающие переводы от >=N отправителей за 24 ч."""
    valid = x.loc[x["_timestamp"].notna()].sort_values("_timestamp", kind="stable")
    if valid.empty:
        return []
    window = pd.Timedelta(hours=24)
    sinks: list[dict[str, Any]] = []
    for receiver, grp in valid.groupby("_receiver", sort=False):
        times = grp["_timestamp"].tolist()
        senders = grp["_sender"].tolist()
        amounts = grp["_amount"].tolist()
        left = 0
        best_senders: set[str] = set()
        best_sum = 0.0
        for right in range(len(grp)):
            while times[right] - times[left] > window:
                left += 1
            win_senders = set(senders[left:right + 1])
            if len(win_senders) >= min_senders and len(win_senders) > len(best_senders):
                best_senders = win_senders
                best_sum = float(sum(amounts[left:right + 1]))
        if best_senders:
            sinks.append({
                "account": str(receiver),
                "unique_senders_24h": len(best_senders),
                "total_received_24h": round(best_sum, 2),
            })
    sinks.sort(key=lambda item: (item["unique_senders_24h"], item["total_received_24h"]), reverse=True)
    return sinks[:15]


def build_executive_summary(pipeline_result: dict[str, Any]) -> dict[str, Any]:
    """Формирует компактную сводку для жюри, отчёта и JSON-экспорта."""
    df_scored: pd.DataFrame = pipeline_result["df_scored"]
    accounts_summary: pd.DataFrame = pipeline_result["accounts_summary"]
    rule_hits = {
        col: int(df_scored[col].astype(bool).sum())
        for col in RULE_WEIGHTS
        if col in df_scored.columns
    }
    top_accounts = (
        accounts_summary.sort_values(["account_risk_score", "total_sent"], ascending=[False, False])
        .head(5)[["account", "account_risk_score", "tx_count", "community_id", "top_reasons"]]
        .to_dict(orient="records")
        if not accounts_summary.empty else []
    )
    return {
        "transactions_total": int(len(df_scored)),
        "accounts_total": int(len(accounts_summary)),
        "high_risk_tx": int((df_scored["risk_level"] == "high").sum()),
        "medium_risk_tx": int((df_scored["risk_level"] == "medium").sum()),
        "low_risk_tx": int((df_scored["risk_level"] == "low").sum()),
        "ml_anomalies": int(df_scored["ml_anomaly"].astype(bool).sum()) if "ml_anomaly" in df_scored.columns else 0,
        "chains_detected": int(len(pipeline_result.get("chains", []))),
        "cycles_detected": int(len(pipeline_result.get("cycles", []))),
        "fanin_sinks": pipeline_result.get("fanin_sinks", []),
        "rule_hits": rule_hits,
        "top_accounts": top_accounts,
        "metrics_report": pipeline_result.get("metrics_report"),
        "disclaimer": pipeline_result.get(
            "disclaimer",
            "Риск-скор — подсказка для приоритета ручной проверки, а не обвинение.",
        ),
    }



def generate_ai_recommendations(
    pipeline_result: dict[str, Any],
    api_key: str | None = None,
    model: str = "gemini-2.5-flash",
    use_llm: bool = False,
) -> dict[str, Any]:
    """Генерирует практические советы по проверке (Gemini API с fallback на локальный советник)."""
    import json
    import os
    import urllib.error
    import urllib.request

    summary = pipeline_result.get("executive_summary") or build_executive_summary(pipeline_result)
    chains = pipeline_result.get("chains", [])
    cycles = pipeline_result.get("cycles", [])
    fanin_sinks = pipeline_result.get("fanin_sinks", [])
    top_accs = summary.get("top_accounts", [])

    items: list[dict[str, str]] = []
    if top_accs:
        lead = top_accs[0]
        items.append({
            "priority": "high",
            "target": str(lead.get("account", "")),
            "action": (
                f"Начните ручную проверку со счёта {lead.get('account')} "
                f"(риск {lead.get('account_risk_score')}, причины: {lead.get('top_reasons') or 'не указаны'}) — "
                "сверьте входящие/исходящие суммы и назначение переводов."
            ),
        })
    if chains:
        c0 = chains[0]
        items.append({
            "priority": "high",
            "target": " -> ".join(c0),
            "action": (
                f"Замечен быстрый проброс ({' -> '.join(c0)}). "
                "Проверьте промежуточный счёт на транзит/дробление и запросите источник средств."
            ),
        })
    if cycles:
        cy0 = cycles[0]
        items.append({
            "priority": "medium",
            "target": " -> ".join(cy0 + [cy0[0]]),
            "action": (
                f"Найден возвратный цикл ({' -> '.join(cy0 + [cy0[0]])}). "
                "Уточните, нет ли технического возврата или взаимозачёта между связанными счетами."
            ),
        })
    if fanin_sinks:
        s0 = fanin_sinks[0]
        items.append({
            "priority": "medium",
            "target": str(s0.get("account", "")),
            "action": (
                f"Счёт-сборщик {s0.get('account')} получил переводы от {s0.get('unique_senders_24h')} "
                f"отправителей за 24 ч ({s0.get('total_received_24h')}). "
                "Проверьте признаки координации или сбора средств под общий вывод."
            ),
        })
    if summary.get("ml_anomalies", 0) > 0:
        items.append({
            "priority": "low",
            "target": "ML-сигнал",
            "action": (
                f"Выявлено {summary['ml_anomalies']} операций с нетипичным сочетанием признаков. "
                "Сравните их с правилами для калибровки порогов."
            ),
        })
    if not items:
        items.append({
            "priority": "low",
            "target": "dataset",
            "action": "Критичных аномалий не найдено; выборочно проверьте самые крупные переводы.",
        })

    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip() if use_llm else ""
    llm_advice: str | None = None
    source = "rule_advisor"

    if key:
        compact_context = {
            "transactions_total": summary.get("transactions_total"),
            "high_risk_tx": summary.get("high_risk_tx"),
            "chains_count": len(chains),
            "cycles_count": len(cycles),
            "fanin_sinks": fanin_sinks[:5],
            "top_accounts": top_accs[:5],
            "rule_hits": summary.get("rule_hits"),
        }
        prompt = (
            "Ты ассистент аналитика по антифроду. Дай 3-5 конкретных советов по ручной проверке "
            "на русском языке без обвинений, в виде гипотез и шагов. JSON: "
            + json.dumps(compact_context, ensure_ascii=False)
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 450},
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
            if text:
                llm_advice = text
                source = "gemini_api"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            llm_advice = None

    return {
        "source": source,
        "disclaimer": "Советы носят рекомендательный характер для приоритета ручной проверки, а не обвинения.",
        "items": items,
        "llm_advice": llm_advice,
    }

def _risk_level(score: int) -> str:
    return "high" if score >= 70 else "medium" if score >= 40 else "low"


def _account_ids(values: pd.Series) -> pd.Series:
    return values.fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")


def _detect_transit(x: pd.DataFrame) -> tuple[pd.Series, list[list[str]]]:
    marked = pd.Series(False, index=x.index, dtype=bool)
    chains: list[list[str]] = []
    ordered = x.loc[x["_timestamp"].notna()].sort_values("_timestamp", kind="stable")
    received: dict[str, list[tuple[pd.Timestamp, float, str, Any]]] = {}
    for idx, row in ordered.iterrows():
        sender, receiver = row["_sender"], row["_receiver"]
        amount, timestamp = float(row["_amount"]), row["_timestamp"]
        for received_at, incoming_amount, source, incoming_idx in received.get(sender, []):
            elapsed = timestamp - received_at
            comparable = incoming_amount > 0 and 0.70 * incoming_amount <= amount <= 1.30 * incoming_amount
            if (pd.Timedelta(0) <= elapsed <= pd.Timedelta(hours=24)
                    and comparable and source != receiver):
                marked.at[idx] = True
                marked.at[incoming_idx] = True
                chains.append([source, sender, receiver])
                break
        received.setdefault(receiver, []).append((timestamp, amount, sender, idx))
    unique = list(dict.fromkeys(tuple(chain) for chain in chains))
    return marked, [list(chain) for chain in unique]


def _select_focus_subgraph(
    graph: nx.DiGraph,
    risk: dict[str, int],
    focus_account: str | None,
    max_nodes: int = 35,
) -> nx.DiGraph:
    """Выбирает читаемый подграф: фокус/топ-рискованные счета и соседи до 2 шагов."""
    if graph.number_of_nodes() <= max_nodes:
        return graph.copy()

    seeds: list[str] = []
    if focus_account is not None and str(focus_account) in graph:
        seeds.append(str(focus_account))

    ranked = sorted(
        graph.nodes,
        key=lambda n: (risk.get(n, 0), graph.in_degree(n) + graph.out_degree(n)),
        reverse=True,
    )
    for n in ranked[:5]:
        if n not in seeds:
            seeds.append(n)

    selected: set[str] = set(seeds)
    frontier = set(seeds)
    for _ in range(2):
        next_frontier: set[str] = set()
        for node in frontier:
            if len(selected) >= max_nodes:
                break
            neighbors = list(graph.predecessors(node)) + list(graph.successors(node))
            neighbors.sort(key=lambda n: risk.get(n, 0), reverse=True)
            for nb in neighbors:
                if nb not in selected and len(selected) < max_nodes:
                    selected.add(nb)
                    next_frontier.add(nb)
        frontier = next_frontier

    return graph.subgraph(selected).copy()


def _make_graph_artifacts(
    graph: nx.DiGraph,
    accounts_summary: pd.DataFrame,
    communities: dict[str, int],
    focus_account: str | None,
    artifact_dir: str | Path = "artifacts",
) -> tuple[str | None, str | None]:
    folder = Path(artifact_dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None, None
    risk = (accounts_summary.set_index("account")["account_risk_score"].to_dict()
            if not accounts_summary.empty else {})
    focus = str(focus_account) if focus_account is not None else None
    nearby: set[str] = set()
    if focus in graph:
        nearby = {focus, *graph.predecessors(focus), *graph.successors(focus)}
        for node in list(nearby):
            nearby.update(graph.predecessors(node))
            nearby.update(graph.successors(node))

    html_path = img_path = None
    try:
        nodes = "".join(
            f"<li style='color:{'#b00020' if risk.get(n, 0) >= 70 else '#222'}'>"
            f"<b>{n}</b> — риск {risk.get(n, 0)}, сообщество {communities.get(n, -1)}"
            f"{' (фокус или сосед до двух шагов)' if n in nearby else ''}</li>"
            for n in graph.nodes
        )
        edges = "".join(
            f"<li>{a} → {b}: сумма {d['amount']:.2f}; операций {d['transactions']}; "
            f"макс. риск {d['max_risk_score']}</li>"
            for a, b, d in graph.edges(data=True)
        )
        html = (
            "<!doctype html><html lang='ru'><meta charset='utf-8'>"
            "<title>TRACE Lite — граф переводов</title><h1>Счета и переводы</h1>"
            "<p>Красным отмечены счета с риском 70 и выше. "
            "<b>Важно:</b> риск-скор — это подсказка и приоритет для ручной проверки аналитиком, а не обвинение.</p>"
            "<h2>Счета</h2><ul>" + nodes + "</ul><h2>Переводы</h2><ul>"
            + edges + "</ul></html>"
        )
        path = folder / "graph.html"
        path.write_text(html, encoding="utf-8")
        html_path = str(path.resolve())
    except OSError:
        pass

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sub = _select_focus_subgraph(graph, risk, focus, max_nodes=35)
        edges_no_loops = [(u, v) for u, v in sub.edges() if u != v]

        fig, ax = plt.subplots(figsize=(12, 8.5))
        if sub.number_of_nodes():
            pos = nx.spring_layout(sub, seed=17, k=1.45, iterations=120)
            node_colors = [risk.get(n, 0) for n in sub.nodes]
            node_sizes = [1100 if n == focus else 680 for n in sub.nodes]

            nx.draw_networkx_edges(
                sub, pos=pos, edgelist=edges_no_loops, ax=ax,
                arrows=True, arrowsize=14, edge_color="#666666", alpha=0.65,
                connectionstyle="arc3,rad=0.06",
            )
            nx.draw_networkx_nodes(
                sub, pos=pos, ax=ax, node_color=node_colors,
                cmap=plt.cm.RdYlGn_r, vmin=0, vmax=100,
                node_size=node_sizes, edgecolors="#222222", linewidths=0.8,
            )
            for n, (x_pos, y_pos) in pos.items():
                ax.text(
                    x_pos, y_pos + 0.06, str(n),
                    fontsize=8.5, fontweight="bold" if n == focus else "normal",
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#111827",
                                edgecolor="none", alpha=0.78),
                    color="#ffffff",
                )
            if focus and focus in graph:
                subtitle = f"фокусный подграф для {focus} ({sub.number_of_nodes()} счетов из {graph.number_of_nodes()})"
            else:
                subtitle = f"подграф по топ-риску ({sub.number_of_nodes()} счетов из {graph.number_of_nodes()})"
            ax.set_title(
                f"TRACE Lite — {subtitle}\n"
                "Подсказка для приоритета ручной проверки, а не обвинение",
                fontsize=11.5, pad=12,
            )
        else:
            ax.text(0.5, 0.5, "Нет счетов и переводов для отображения",
                    ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        path = folder / "graph.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        img_path = str(path.resolve())
    except (ImportError, OSError, ValueError):
        pass
    return html_path, img_path


def run_pipeline(
    df: pd.DataFrame,
    save_results_path: str | None = "results.csv",
    focus_account: str | None = None,
    use_ml: bool = False,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Оценить переводы и вернуть таблицы, цепочки и пути к артефактам."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df должен быть pandas.DataFrame")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Отсутствуют обязательные колонки: " + ", ".join(missing))
    if df.empty:
        raise ValueError("Входной датасет пуст")

    x = df.copy().reset_index(drop=True)
    x["transaction_id"] = (x["transaction_id"].fillna("").astype(str).str.strip()
                           .replace("", "MISSING_ID"))
    x["sender_account"] = _account_ids(x["sender_account"])
    x["receiver_account"] = _account_ids(x["receiver_account"])
    x["_timestamp"] = pd.to_datetime(x["timestamp"], errors="coerce", utc=True)
    x["_amount"] = pd.to_numeric(x["amount"], errors="coerce").fillna(0).clip(lower=0)
    x["_sender"], x["_receiver"] = x["sender_account"], x["receiver_account"]

    hours = x["_timestamp"].dt.hour
    x["rule_night"] = hours.isin(range(0, 6))
    med = x.groupby("_sender")["_amount"].transform("median").replace(0, np.nan)
    ratio = x["_amount"] / med
    threshold = max(float(x["_amount"].median()) * 8, 10_000.0)
    x["rule_amount"] = (((ratio >= 4) & x["_amount"].gt(0))
                        | x["_amount"].ge(threshold)).fillna(False)

    ordered = x.assign(_order=np.arange(len(x))).sort_values(
        ["_sender", "_receiver", "_timestamp", "_order"],
        na_position="last", kind="stable")
    first_indices = ordered.drop_duplicates(["_sender", "_receiver"]).index
    x["rule_new_recipient"] = x.index.isin(first_indices)
    x["rule_transit"], chains = _detect_transit(x)

    x["rule_burst"] = False
    valid = x.loc[x["_timestamp"].notna()].sort_values(
        ["_sender", "_timestamp"], kind="stable")
    hour_ns = 60 * 60 * 1_000_000_000
    for _, group in valid.groupby("_sender", sort=False):
        indices = group.index.to_numpy()
        times = group["_timestamp"].astype("int64").to_numpy()
        left = 0
        for right in range(len(group)):
            while times[right] - times[left] > hour_ns:
                left += 1
            if right - left + 1 >= 4:
                x.loc[indices[left:right + 1], "rule_burst"] = True
    x["rule_fanout"] = _detect_fanout(x)

    base_graph = nx.DiGraph()
    for _, row in x.iterrows():
        a, b = row["_sender"], row["_receiver"]
        amount = float(row["_amount"])
        if base_graph.has_edge(a, b):
            base_graph[a][b]["amount"] += amount
            base_graph[a][b]["transactions"] += 1
        else:
            base_graph.add_edge(a, b, amount=amount, transactions=1, max_risk_score=0)

    x["rule_cycle"], cycles = _detect_cycles(x, base_graph)
    fanin_sinks = _detect_fanin_sinks(x)

    # Combine all evidence while avoiding double-counting closely related signals.
    score = sum(x[c].astype(int) * RULE_WEIGHTS[c] for c in RULE_INDEPENDENT)
    for related_rules in RULE_MAX_GROUPS:
        group_contributions = pd.concat(
            [x[c].astype(int) * RULE_WEIGHTS[c] for c in related_rules], axis=1
        )
        score = score + group_contributions.max(axis=1)
    x["ml_anomaly"] = False
    if use_ml and len(x) >= 20:
        try:
            from sklearn.ensemble import IsolationForest
            features = pd.DataFrame({
                "log_amount": np.log1p(x["_amount"]),
                "hour": hours.fillna(12),
                "sender_count": x.groupby("_sender")["_sender"].transform("size"),
            })
            x["ml_anomaly"] = IsolationForest(
                random_state=17, contamination="auto"
            ).fit_predict(features) == -1
            score = score + x["ml_anomaly"].astype(int) * 10
        except (ImportError, ValueError):
            x["ml_anomaly"] = False

    x["risk_score"] = pd.to_numeric(score, errors="coerce").fillna(0).clip(0, 100).astype(int)
    x["risk_level"] = x["risk_score"].map(_risk_level)

    def make_reasons(row: pd.Series) -> str:
        contributing_rules = [c for c in RULE_INDEPENDENT if bool(row[c])]
        for related_rules in RULE_MAX_GROUPS:
            active = [c for c in related_rules if bool(row[c])]
            if active:
                contributing_rules.append(max(active, key=lambda c: RULE_WEIGHTS[c]))
        contributing_rules.sort(key=lambda c: RULE_WEIGHTS[c], reverse=True)
        reasons = [RULE_LABELS[c] for c in contributing_rules]
        if bool(row["ml_anomaly"]):
            reasons.append("нетипичное сочетание признаков")
        return "; ".join(reasons[:3]) if reasons else "явных сигналов риска нет"

    x["reasons"] = x.apply(make_reasons, axis=1)
    graph = nx.DiGraph()
    for _, row in x.iterrows():
        a, b = row["_sender"], row["_receiver"]
        amount, risk_score = float(row["_amount"]), int(row["risk_score"])
        if graph.has_edge(a, b):
            edge = graph[a][b]
            edge["amount"] += amount
            edge["transactions"] += 1
            edge["max_risk_score"] = max(edge["max_risk_score"], risk_score)
        else:
            graph.add_edge(a, b, amount=amount, transactions=1,
                           max_risk_score=risk_score)

    components = list(nx.connected_components(graph.to_undirected()))
    community_by_account = {
        account: cid for cid, component in enumerate(components) for account in component
    }
    x["community_id"] = x["_sender"].map(community_by_account).fillna(-1).astype(int)

    account_rows = []
    for account in sorted(set(x["_sender"]) | set(x["_receiver"])):
        sent, received = x[x["_sender"] == account], x[x["_receiver"] == account]
        account_rows.append({
            "account": account,
            "account_risk_score": int(max(
                sent["risk_score"].max() if len(sent) else 0,
                received["risk_score"].max() if len(received) else 0)),
            "tx_count": len(sent) + len(received),
            "total_sent": float(sent["_amount"].sum()),
            "total_received": float(received["_amount"].sum()),
            "outgoing_count": len(sent),
            "incoming_count": len(received),
            "community_id": community_by_account.get(account, -1),
            "top_reasons": "; ".join(
                sent.sort_values("risk_score", ascending=False)["reasons"].head(2)),
        })
    accounts_summary = pd.DataFrame(account_rows, columns=[
        "account", "account_risk_score", "tx_count", "total_sent", "total_received",
        "outgoing_count", "incoming_count", "community_id", "top_reasons"])

    community_rows = []
    for cid, component in enumerate(components):
        related = x[x["_sender"].isin(component) | x["_receiver"].isin(component)]
        community_rows.append({
            "community_id": cid,
            "nodes_count": len(component),
            "total_amount": float(related["_amount"].sum()),
            "max_risk_score": int(related["risk_score"].max()) if len(related) else 0,
            "sample_accounts": ", ".join(sorted(component)[:5]),
        })
    communities_df = pd.DataFrame(community_rows, columns=[
        "community_id", "nodes_count", "total_amount", "max_risk_score",
        "sample_accounts"])

    df_scored = x.drop(columns=["_timestamp", "_amount", "_sender", "_receiver"])
    results_csv_path = None
    if save_results_path:
        output = Path(save_results_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        df_scored.to_csv(output, index=False)
        results_csv_path = str(output.resolve())

    if save_artifacts:
        html_path, img_path = _make_graph_artifacts(
            graph, accounts_summary, community_by_account, focus_account)
    else:
        html_path = img_path = None
    label_col = detect_label_column(df)
    metrics_report = None
    if label_col is not None:
        try:
            metrics_report = {
                "label_column": label_col,
                "metrics": classification_metrics(df[label_col], df_scored["risk_score"] >= 70),
            }
        except ValueError:
            metrics_report = {"label_column": label_col, "metrics": None, "note": "Не удалось сопоставить разметку"}
    else:
        metrics_report = {"label_column": None, "metrics": None, "note": "Эталонная колонка разметки в CSV не найдена"}

    focused_account = str(focus_account) if focus_account else (
        str(accounts_summary.sort_values("account_risk_score", ascending=False).iloc[0]["account"])
        if not accounts_summary.empty else None
    )
    focus_report = build_account_report(focused_account, df_scored, accounts_summary, chains) if focused_account else None

    output_dict = {
        "df_scored": df_scored,
        "accounts_summary": accounts_summary,
        "communities_df": communities_df,
        "chains": chains,
        "cycles": cycles,
        "fanin_sinks": fanin_sinks,
        "graph_html_path": html_path,
        "graph_img_path": img_path,
        "results_csv_path": results_csv_path,
        "metrics_report": metrics_report,
        "focus_report": focus_report,
        "disclaimer": "Риск-скор — подсказка для приоритета ручной проверки, а не обвинение.",
    }
    output_dict["executive_summary"] = build_executive_summary(output_dict)
    output_dict["ai_recommendations"] = generate_ai_recommendations(output_dict, api_key="")
    return output_dict


def generate_demo_csv(path: str | Path = "demo_transactions.csv", n: int = 1000) -> str:
    """Создать синтетический CSV с цепочкой ACC001 → ACC002 → ACC003."""
    if n < 3:
        raise ValueError("n должен быть не меньше 3")
    rng = np.random.default_rng(17)
    accounts = [f"ACC{i:03d}" for i in range(30)]
    demo = pd.DataFrame({
        "transaction_id": [f"TX{i:05d}" for i in range(n)],
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC").astype(str),
        "sender_account": rng.choice(accounts, size=n),
        "receiver_account": rng.choice(accounts, size=n),
        "amount": rng.lognormal(mean=5, sigma=1, size=n).round(2),
    })
    demo.loc[0, ["timestamp", "sender_account", "receiver_account", "amount"]] = [
        "2026-01-01T02:00:00Z", "ACC001", "ACC002", 8000]
    demo.loc[1, ["timestamp", "sender_account", "receiver_account", "amount"]] = [
        "2026-01-01T02:20:00Z", "ACC002", "ACC003", 7800]
    demo.to_csv(path, index=False)
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRACE Lite transaction risk engine")
    parser.add_argument("input", nargs="?", default="transactions.csv")
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--focus", default=None)
    parser.add_argument("--ml", action="store_true")
    parser.add_argument("--generate-demo", action="store_true")
    args = parser.parse_args()
    if args.generate_demo or not Path(args.input).exists():
        generate_demo_csv(args.input)
    result = run_pipeline(
        pd.read_csv(args.input),
        save_results_path=args.output,
        focus_account=args.focus,
        use_ml=args.ml,
    )
    print(f"Операций: {len(result['df_scored'])}; results: {result['results_csv_path']}; "
          f"HTML: {result['graph_html_path']}; PNG: {result['graph_img_path']}")
