import gc
import numpy as np
import polars as pl
import scipy.sparse as sp


from src.config import US_PER_DAY, US_PER_HOUR
from src.data import hist_before


def compute_covisit_for_seeds(
    all_seeds: pl.DataFrame,
    h14: pl.DataFrame,
    item_deg: pl.DataFrame,
    cat: pl.DataFrame,
    seed_chunk: int = 3_000,
) -> pl.DataFrame:
    """Считает co-visitation (cosine, сессионный и целевой) для набора seed-объявлений."""
    keys = ["user_id", "microcat_id", "region_id"]
    # Переиспользуем 35 последних активных объявлений пользователя в сегменте для всех его seed-объявлений.
    seeds = (h14.join(all_seeds.rename({"seed_id":"item_id"}),
                      on=["item_id","microcat_id","region_id"], how="semi")
             .select(*keys, pl.col("item_id").alias("seed_id"), pl.col("ts").alias("seed_ts"))
             .join(item_deg.rename({"item_id":"seed_id","deg":"seed_deg"}),on="seed_id"))
    histories = (h14.join(seeds.select(keys).unique(), on=keys, how="semi")
                 .join(cat.select("item_id"), on="item_id", how="semi")
                 .join(item_deg.rename({"deg":"item_deg"}), on="item_id")
                 .sort(["ts","item_id"], descending=[True,False])
                 .group_by(keys).agg(pl.struct("item_id","ts","w","item_deg").head(35).alias("events"))
                 .with_row_index("idx"))
    seeds = (seeds.join(histories.select(*keys,"idx"), on=keys)
             .select("seed_id","seed_ts","seed_deg","idx").sort("seed_id"))
    events = histories["events"]
    del histories
    ids = seeds["seed_id"].to_numpy()
    i2i_parts = []
    start = 0
    while start < seeds.height:
        stop = min(start + 80000, seeds.height)
        if stop < seeds.height:
            stop = int(np.searchsorted(ids, ids[stop-1], side="right"))
        print(f"  Co-visitation events: {start:,} / {seeds.height:,}", flush=True)
        chunk = seeds.slice(start, stop-start)
        seed_ev = (chunk.with_columns(events.gather(chunk["idx"])).drop("idx")
                   .explode("events").unnest("events"))
        start = stop
        dt_expr = (pl.col("ts") - pl.col("seed_ts")).abs()
        part = (
            seed_ev
            .filter((pl.col("item_id") != pl.col("seed_id")) & (dt_expr <= 3 * US_PER_DAY))
            .with_columns([
                (pl.col("w") / (1.0 + dt_expr / US_PER_DAY)).alias("pair_w"),
                pl.when(dt_expr <= 6 * US_PER_HOUR).then(pl.col("w")).otherwise(0.0).alias("sess_w"),
                pl.when(pl.col("w") >= 3.0)
                .then(pl.col("w") / (1.0 + dt_expr / US_PER_DAY))
                .otherwise(0.0)
                .alias("msg_w"),
            ])
            .group_by(["seed_id", "item_id"])
            .agg([
                (1.0 / (1.0+dt_expr / (US_PER_HOUR / 12))).sum().cast(pl.Float32).alias("near_cos"),
                ((pl.col("ts")>pl.col("seed_ts")) & (dt_expr<US_PER_HOUR)).sum().cast(pl.Float32).alias("after_cos"),
                (pl.col("w")>=5).sum().cast(pl.Float32).alias("msg_cos"),
                pl.col("seed_deg").first(), pl.col("item_deg").first(),
                pl.col("pair_w").sum().cast(pl.Float32).alias("i2i_raw"),
                pl.col("sess_w").sum().cast(pl.Float32).alias("i2i_sess_raw"),
                pl.col("msg_w").sum().cast(pl.Float32).alias("i2i_msg_raw"),
                pl.len().cast(pl.Float32).alias("i2i_cnt"),
            ])
            .with_columns(
                (
                    (pl.col("seed_deg").fill_null(1.0) + 5.0).sqrt()
                    * (pl.col("item_deg").fill_null(1.0) + 5.0).sqrt()
                )
                .cast(pl.Float32)
                .alias("denom")
            )
            .with_columns([
                *[(pl.col(k)/pl.col("denom")).cast(pl.Float32).alias(k) for k in ("near_cos","after_cos","msg_cos")],
                (pl.col("i2i_raw") / pl.col("denom")).cast(pl.Float32).alias("i2i_cos"),
                (pl.col("i2i_sess_raw") / pl.col("denom")).cast(pl.Float32).alias("i2i_sess_cos"),
                (pl.col("i2i_msg_raw") / pl.col("denom")).cast(pl.Float32).alias("i2i_msg_cos"),
            ])
            .drop(["seed_deg", "item_deg", "denom", "i2i_sess_raw", "i2i_msg_raw"])
            .sort(["seed_id", "i2i_cos","item_id"], descending=[False, True,False])
            .group_by("seed_id")
            .head(70)
            .with_columns(
                pl.col("i2i_cos").rank("ordinal", descending=True).over("seed_id").cast(pl.Float32).alias("i2i_rank")
            )
        )
        i2i_parts.append(part)
        del seed_ev, chunk
        gc.collect()

    if not i2i_parts:
        return pl.DataFrame(
            schema={
                "near_cos":pl.Float32,"after_cos":pl.Float32,"msg_cos":pl.Float32,
                "seed_id": pl.Int32,
                "item_id": pl.Int32,
                "i2i_raw": pl.Float32,
                "i2i_cnt": pl.Float32,
                "i2i_cos": pl.Float32,
                "i2i_sess_cos": pl.Float32,
                "i2i_msg_cos": pl.Float32,
                "i2i_rank": pl.Float32,
            }
        )
    return pl.concat(i2i_parts)


def choose_seeds(uh, reqs):
    keys = ["user_id","microcat_id","region_id"]
    return (uh.join(reqs.select(keys).unique(),on=keys,how="semi")
            .with_columns(((1+pl.col("uh_views").log1p()+2*pl.col("uh_fav")) /
                          (1+pl.col("uh_hours_ago")/6).sqrt()).cast(pl.Float32).alias("uh_score"))
            .sort(["uh_score","item_id"],descending=[True,False]).group_by(keys).head(9)
            .select(*keys,"item_id","uh_score"))


def build_u2i_pairs(
    user_seeds: pl.DataFrame,
    i2i_all: pl.DataFrame,
    prior_msgs: pl.DataFrame,
) -> pl.DataFrame:
    """Агрегирует multi-seed u2i кандидатов от последних объявлений пользователя."""
    return (
        user_seeds.rename({"item_id": "seed_id"})
        .join(i2i_all.select(["seed_id", "item_id", "i2i_cos","near_cos","msg_cos"]), on="seed_id", how="inner")
        .group_by(["user_id", "microcat_id", "region_id", "item_id"])
        .agg([
            (pl.col("i2i_cos") * pl.col("uh_score")).max().cast(pl.Float32).alias("knn_max"),
            (pl.col("near_cos") * pl.col("uh_score")).sum().cast(pl.Float32).alias("knn_near"),
            (pl.col("msg_cos") * pl.col("uh_score")).sum().cast(pl.Float32).alias("knn_msg"),
            (pl.col("i2i_cos") * pl.col("uh_score")).sum().cast(pl.Float32).alias("u2i_score"),
            pl.len().cast(pl.Float32).alias("u2i_cnt"),
        ])
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .sort(["user_id", "microcat_id", "region_id", "u2i_score","item_id"], descending=[False, False, False, True,False])
        .group_by(["user_id", "microcat_id", "region_id"])
        .head(100)
        .with_columns(
            pl.col("u2i_score")
            .rank("ordinal", descending=True)
            .over(["user_id", "microcat_id", "region_id"])
            .cast(pl.Float32)
            .alias("u2i_rank")
        )
    )


def _topk_dot_batched(
    query_vecs: np.ndarray,
    cand_vecs: np.ndarray,
    cand_item_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Батчевый top-K по скалярному произведению с ограничением памяти на матрицу скоров."""
    n_q = query_vecs.shape[0]
    n_c = cand_vecs.shape[0]
    if n_q == 0 or n_c == 0:
        return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)

    k_eff = min(k, n_c)
    cand_t = cand_vecs.T
    q_batch = max(32, min(1024, int(25_000_000 // max(1, n_c))))

    out_ids = np.empty((n_q, k_eff), dtype=np.int32)
    out_scores = np.empty((n_q, k_eff), dtype=np.float32)

    for s in range(0, n_q, q_batch):
        e = min(s + q_batch, n_q)
        scores = query_vecs[s:e] @ cand_t
        if n_c <= k_eff:
            top_idx = np.argsort(-scores, axis=1)
        else:
            part_idx = np.argpartition(scores, -k_eff, axis=1)[:, -k_eff:]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top_idx = np.take_along_axis(part_idx, order, axis=1)
        out_ids[s:e] = cand_item_ids[top_idx]
        out_scores[s:e] = np.take_along_axis(scores, top_idx, axis=1)

    return out_ids, out_scores


def run_svd_stage_to_disk(
    hist: pl.LazyFrame,
    cat: pl.DataFrame,
    cutoff: int,
    reqs_meta: pl.DataFrame,
    prior_msgs: pl.DataFrame,
    save_prefix: str,
    days: int = 14,
    factors: int = 32,
) -> None:
    """Обучает TruncatedSVD с IDF-сглаживанием, ищет соседей внутри (microcat_id, region_id) и сохраняет на диск."""
    h_svd = (
        hist_before(hist, cutoff)
        .filter(pl.col("event_time_offset_us") >= cutoff - days * US_PER_DAY)
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(8.0)
            .when(pl.col("event_type") == "favorite").then(4.0)
            .otherwise(1.0)
            .alias("w")
        )
        .group_by(["user_id", "item_id"])
        .agg(pl.col("w").sum().cast(pl.Float32).alias("w"))
        .collect(engine="streaming")
    )

    active_items = h_svd.group_by("item_id").len().filter(pl.col("len") >= 3).select("item_id")
    h_svd = h_svd.join(active_items, on="item_id", how="semi")

    u_map = h_svd.select("user_id").unique().sort("user_id").with_row_index("u_idx")
    i_map = h_svd.select("item_id").unique().sort("item_id").with_row_index("i_idx")
    h_svd = h_svd.join(u_map, on="user_id", how="inner").join(i_map, on="item_id", how="inner")

    mat = sp.csr_matrix(
        (np.log1p(h_svd["w"].to_numpy()), (h_svd["u_idx"].to_numpy(), h_svd["i_idx"].to_numpy())),
        shape=(u_map.height, i_map.height),
        dtype=np.float32,
    )
    del h_svd, active_items
    gc.collect()

    # Мягкое IDF-демпфирование популярности
    col_nnz = np.bincount(mat.indices, minlength=mat.shape[1]).astype(np.float32)
    col_scale = (col_nnz + 10.0) ** (-0.25)
    mat = mat @ sp.diags(col_scale, dtype=np.float32)

    from src.svd import fit_svd
    u_factors, i_factors = fit_svd(mat, factors)
    i_norms = (np.linalg.norm(i_factors, axis=1) + 1e-8).astype(np.float32)
    i_factors_norm = i_factors / i_norms[:, None]

    del mat, col_nnz, col_scale
    gc.collect()

    cat_mapped = (
        i_map.join(cat.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="inner")
        .drop_nulls(subset=["microcat_id", "region_id"])
    )
    seg_to_items = {}
    for seg_df in cat_mapped.partition_by(["microcat_id", "region_id"], as_dict=False):
        key = (int(seg_df["microcat_id"][0]), int(seg_df["region_id"][0]))
        seg_to_items[key] = (seg_df["item_id"].to_numpy(), seg_df["i_idx"].to_numpy())
    del cat_mapped

    # 1) SVD i2i внутри своего (microcat_id, region_id)
    uniq_anchors = (
        reqs_meta.select(["anchor_item_id", "microcat_id", "region_id"])
        .drop_nulls(subset=["microcat_id", "region_id"])
        .unique()
        .join(i_map, left_on="anchor_item_id", right_on="item_id", how="inner")
    )
    i2i_parts = []
    for seg_a in uniq_anchors.partition_by(["microcat_id", "region_id"], as_dict=False):
        key = (int(seg_a["microcat_id"][0]), int(seg_a["region_id"][0]))
        if key not in seg_to_items:
            continue
        seg_item_ids, seg_i_idxs = seg_to_items[key]
        if len(seg_item_ids) <= 1:
            continue

        q_vecs = i_factors_norm[seg_a["i_idx"].to_numpy()]
        c_vecs = i_factors_norm[seg_i_idxs]
        sim_ids, _ = _topk_dot_batched(q_vecs, c_vecs, seg_item_ids, k=36)

        a_ids = seg_a["anchor_item_id"].to_numpy()
        part = (
            pl.DataFrame({
                "anchor_item_id": np.repeat(a_ids, sim_ids.shape[1]),
                "item_id": sim_ids.ravel(),
            })
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .group_by("anchor_item_id")
            .head(35)
        )
        i2i_parts.append(part)

    svd_i2i_table = (
        pl.concat(i2i_parts)
        if i2i_parts
        else pl.DataFrame(schema={"anchor_item_id": pl.Int32, "item_id": pl.Int32})
    )
    svd_i2i_table.write_parquet(f"{save_prefix}_svd_i2i.parquet")
    del i2i_parts, svd_i2i_table, uniq_anchors, i_factors_norm
    gc.collect()

    # 2) SVD u2i внутри нужного пользователю (microcat_id, region_id)
    uniq_user_segs = (
        reqs_meta.select(["user_id", "microcat_id", "region_id"])
        .drop_nulls(subset=["microcat_id", "region_id"])
        .unique()
        .join(u_map, on="user_id", how="inner")
    )
    u2i_parts = []
    for seg_u in uniq_user_segs.partition_by(["microcat_id", "region_id"], as_dict=False):
        key = (int(seg_u["microcat_id"][0]), int(seg_u["region_id"][0]))
        if key not in seg_to_items:
            continue
        seg_item_ids, seg_i_idxs = seg_to_items[key]
        if len(seg_item_ids) == 0:
            continue

        q_vecs = u_factors[seg_u["u_idx"].to_numpy()]
        c_vecs = i_factors[seg_i_idxs]
        rec_ids, _ = _topk_dot_batched(q_vecs, c_vecs, seg_item_ids, k=45)

        u_ids = seg_u["user_id"].to_numpy()
        n_rep = rec_ids.shape[1]
        part = (
            pl.DataFrame({
                "user_id": np.repeat(u_ids, n_rep),
                "microcat_id": np.full(len(u_ids) * n_rep, key[0], dtype=np.int32),
                "region_id": np.full(len(u_ids) * n_rep, key[1], dtype=np.int32),
                "item_id": rec_ids.ravel(),
            })
            .join(prior_msgs, on=["user_id", "item_id"], how="anti")
            .group_by(["user_id", "microcat_id", "region_id"])
            .head(35)
        )
        u2i_parts.append(part)

    svd_u2i_table = (
        pl.concat(u2i_parts)
        if u2i_parts
        else pl.DataFrame(
            schema={"user_id": pl.Int32, "microcat_id": pl.Int32, "region_id": pl.Int32, "item_id": pl.Int32}
        )
    )
    svd_u2i_table.write_parquet(f"{save_prefix}_svd_u2i.parquet")
    del u2i_parts, svd_u2i_table, uniq_user_segs, seg_to_items

    # Сохраняем компактные факторы (float16) на диск
    uniq_users = reqs_meta.select("user_id").unique()
    user_mapped = uniq_users.join(u_map, on="user_id", how="inner")
    u_sub_factors = u_factors[user_mapped["u_idx"].to_numpy()].astype(np.float16)
    u_sub_map = user_mapped.select("user_id").with_row_index("u_sub_idx")

    u_sub_map.write_parquet(f"{save_prefix}_u_sub_map.parquet")
    np.save(f"{save_prefix}_u_sub_factors.npy", u_sub_factors)
    i_map.write_parquet(f"{save_prefix}_i_map.parquet")
    np.save(f"{save_prefix}_i_factors_f16.npy", i_factors.astype(np.float16))
    np.save(f"{save_prefix}_i_norms.npy", i_norms)

    del u_factors, i_factors, i_norms, u_map, i_map, user_mapped, u_sub_map, u_sub_factors
    gc.collect()


def compute_svd_dot_features(
    df_ids: pl.DataFrame,
    u_sub_map: pl.DataFrame,
    i_map: pl.DataFrame,
    u_sub_factors_f16: np.ndarray,
    i_factors_f16: np.ndarray,
    i_norms: np.ndarray,
    chunk_size: int = 250_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Считает скалярные произведения SVD (user-item и cosine anchor-item) чанками."""
    mapped = (
        df_ids.select(["user_id", "anchor_item_id", "item_id"])
        .join(u_sub_map, on="user_id", how="left")
        .join(i_map.rename({"item_id": "anchor_item_id", "i_idx": "a_idx"}), on="anchor_item_id", how="left")
        .join(i_map, on="item_id", how="left")
    )
    u_arr = mapped["u_sub_idx"].fill_null(-1).to_numpy()
    a_arr = mapped["a_idx"].fill_null(-1).to_numpy()
    i_arr = mapped["i_idx"].fill_null(-1).to_numpy()

    n = len(u_arr)
    u2i_dot = np.zeros(n, dtype=np.float32)
    i2i_cos = np.zeros(n, dtype=np.float32)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        uu, aa, ii = u_arr[s:e], a_arr[s:e], i_arr[s:e]

        mask_u = (uu >= 0) & (ii >= 0)
        if mask_u.any():
            uf = u_sub_factors_f16[uu[mask_u]].astype(np.float32)
            itf = i_factors_f16[ii[mask_u]].astype(np.float32)
            u2i_dot[s:e][mask_u] = np.einsum("ij,ij->i", uf, itf)

        mask_a = (aa >= 0) & (ii >= 0)
        if mask_a.any():
            af = i_factors_f16[aa[mask_a]].astype(np.float32)
            itf = i_factors_f16[ii[mask_a]].astype(np.float32)
            dot_ai = np.einsum("ij,ij->i", af, itf)
            i2i_cos[s:e][mask_a] = dot_ai / (i_norms[aa[mask_a]] * i_norms[ii[mask_a]])

    return u2i_dot, i2i_cos

