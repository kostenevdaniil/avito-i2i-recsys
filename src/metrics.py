import os
import numpy as np
import polars as pl


def calc_metrics(
    preds_df: pl.DataFrame,
    reqs_df: pl.DataFrame,
    k_ndcg: int = 10,
    k_recall: int = 100,
) -> tuple[float, float]:
    """Считает NDCG@10 и Recall@100 по таблице предсказаний."""
    joined = reqs_df.select(["request_id", "target_items"]).join(preds_df, on="request_id", how="left")
    discounts = 1.0 / np.log2(np.arange(2, k_ndcg + 2))
    ndcgs, recalls = [], []

    for targets, preds in zip(joined["target_items"].to_list(), joined["pred_items"].to_list()):
        t_set = set(targets)
        if not preds:
            ndcgs.append(0.0)
            recalls.append(0.0)
            continue
        recalls.append(sum(1 for x in preds[:k_recall] if x in t_set) / len(t_set))
        dcg = sum(discounts[i] for i, x in enumerate(preds[:k_ndcg]) if x in t_set)
        idcg = discounts[: min(k_ndcg, len(t_set))].sum()
        ndcgs.append(dcg / idcg)

    return float(np.mean(ndcgs)), float(np.mean(recalls))


def eval_candidate_pool_from_parquet(parquet_path: str, reqs_df: pl.DataFrame) -> None:
    """Печатает вклад каждого источника кандидатов в Recall@pool."""
    lf = pl.scan_parquet(parquet_path)
    targets_map = dict(zip(reqs_df["request_id"].to_list(), [set(x) for x in reqs_df["target_items"].to_list()]))

    def _eval_flag(col_name: str | None, label: str) -> None:
        sub = lf if col_name is None else lf.filter(pl.col(col_name) > 0)
        grouped = sub.group_by("request_id").agg(pl.col("item_id").alias("cands")).collect(engine="streaming")
        cands_map = dict(zip(grouped["request_id"].to_list(), grouped["cands"].to_list()))
        recalls, sizes = [], []
        for rid, t_set in targets_map.items():
            cands = cands_map.get(rid)
            if not cands:
                recalls.append(0.0)
                sizes.append(0)
                continue
            c_set = set(cands)
            recalls.append(len(t_set & c_set) / len(t_set))
            sizes.append(len(c_set))
        print(f"{label:36s} | Recall@pool: {np.mean(recalls):.5f} | ср. кандидатов: {np.mean(sizes):.1f}")

    print("\nСтатистика стадии кандидатогенерации (Val):")
    _eval_flag("is_from_uh", "1. User History (uh)")
    _eval_flag("is_from_i2i", "2. Cosine i2i")
    _eval_flag("is_from_u2i", "3. Multi-seed u2i (top-9)")
    _eval_flag("is_from_svd_i2i", "4. SVD i2i")
    _eval_flag("is_from_svd_u2i", "5. SVD u2i")
    _eval_flag(None, "ИТОГО объединённый пул")


def zscore_per_request(req_ids: pl.Series, scores: np.ndarray) -> np.ndarray:
    """Нормирует скоры модели внутри каждого request_id перед блендингом."""
    tmp = pl.DataFrame({"request_id": req_ids, "s": scores.astype(np.float32)})
    normed = tmp.select(
        (
            (pl.col("s") - pl.col("s").mean().over("request_id"))
            / (pl.col("s").std().over("request_id").fill_null(1.0) + 1e-6)
        )
        .fill_null(0.0)
        .alias("z")
    )
    return normed["z"].to_numpy()


def validate_submission(
    csv_path: str,
    reqs_raw: pl.DataFrame,
    cat: pl.DataFrame,
    prior_msgs_df: pl.DataFrame,
    max_mb: float | None = None,
) -> None:
    """Проверяет сабмит на соответствие всем правилам задачи."""
    size_mb = os.path.getsize(csv_path) / (1024 * 1024)
    sub = pl.read_csv(csv_path, schema_overrides={"request_id": pl.String, "item_ids": pl.String})

    assert sub.columns == ["request_id", "item_ids"], f"Неверный заголовок: {sub.columns}"
    assert sub.height == reqs_raw.height, f"Число строк {sub.height} != {reqs_raw.height}"
    assert (sub["request_id"] == reqs_raw["request_id"]).all(), "Нарушен порядок request_id"
    if max_mb is not None:
        assert size_mb <= max_mb, f"Файл {size_mb:.2f} МБ превышает лимит {max_mb} МБ"

    sub_lists = sub.with_columns(
        pl.when(pl.col("item_ids").fill_null("") == "")
        .then(pl.lit([], dtype=pl.List(pl.Int32)))
        .otherwise(pl.col("item_ids").replace("", None).str.split(" ").cast(pl.List(pl.Int32)))
        .alias("items")
    )
    max_len = sub_lists.select(pl.col("items").list.len().max()).item()
    empty_cnt = sub_lists.filter(pl.col("items").list.len() == 0).height
    dup_cnt = sub_lists.filter(pl.col("items").list.len() != pl.col("items").list.n_unique()).height

    assert max_len <= 10, f"Найдены строки длиннее 10: {max_len}"
    assert dup_cnt == 0, f"Найдены дубликаты в рекомендациях: {dup_cnt}"

    exp = (
        sub_lists.select(["request_id", "items"])
        .explode("items")
        .drop_nulls()
        .rename({"items": "item_id"})
        .join(reqs_raw.select(["request_id", "user_id", "anchor_item_id"]), on="request_id", how="inner")
        .join(
            cat.select(["item_id", "microcat_id", "region_id"]).rename(
                {"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"}
            ),
            on="anchor_item_id",
            how="left",
        )
        .join(
            cat.select(["item_id", "microcat_id", "region_id"]).rename(
                {"microcat_id": "i_mc", "region_id": "i_reg"}
            ),
            on="item_id",
            how="left",
        )
    )

    anchor_leaks = exp.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
    inactive_or_wrong_seg = exp.filter(
        pl.col("i_mc").is_null() | (pl.col("i_mc") != pl.col("a_mc")) | (pl.col("i_reg") != pl.col("a_reg"))
    ).height
    msg_leaks = exp.join(prior_msgs_df, on=["user_id", "item_id"], how="semi").height

    assert anchor_leaks == 0, f"В выдачу попал anchor_item_id: {anchor_leaks}"
    assert inactive_or_wrong_seg == 0, f"Неактивные или чужая категория/регион: {inactive_or_wrong_seg}"
    assert msg_leaks == 0, f"Попали объявления с прошлыми сообщениями: {msg_leaks}"

    print(
        f"OK: {os.path.basename(csv_path)} | {sub.height:,} строк | "
        f"{size_mb:.2f} МБ | пустых: {empty_cnt} | нарушений: 0"
    )



