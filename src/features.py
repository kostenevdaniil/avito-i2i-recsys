import gc
import os
import shutil
import numpy as np
import polars as pl

from src.candidates import (
    choose_seeds, build_u2i_pairs,
    compute_covisit_for_seeds,
    compute_svd_dot_features,
    run_svd_stage_to_disk,
)
from src.config import SLICES, US_PER_DAY, US_PER_HOUR
from src.data import build_time_slice_requests, load_h14_and_deg, prepare_user_and_item_stats
from src.metrics import eval_candidate_pool_from_parquet


def assemble_features_for_batch(
    b_reqs: pl.DataFrame,
    cat: pl.DataFrame,
    prior_msgs: pl.DataFrame,
    cutoff: int,
    item_stats: pl.DataFrame,
    top_reg: pl.DataFrame,
    top_loc: pl.DataFrame,
    user_stats: pl.DataFrame,
    user_loc_pref: pl.DataFrame,
    uh_all: pl.DataFrame,
    i2i_anchor: pl.DataFrame,
    u2i_pairs: pl.DataFrame,
    svd_i2i_table: pl.DataFrame,
    svd_u2i_table: pl.DataFrame,
    u_sub_map: pl.DataFrame,
    i_map: pl.DataFrame,
    u_sub_factors_f16: np.ndarray,
    i_factors_f16: np.ndarray,
    i_norms: np.ndarray,
) -> pl.DataFrame:
    """Объединяем кандидатов из всех источников и собираем матрицу признаков для батча запросов."""
    b_users = b_reqs.select("user_id").unique()
    b_uh = (
        uh_all.join(b_users, on="user_id", how="semi")
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
    )
    keys = ["user_id","microcat_id","region_id"]
    b_uh = (b_uh.with_columns(
        pl.col("uh_hours_ago").rank("ordinal").over(keys).alias("last_rank"),
        pl.col("fav_age").rank("ordinal").over(keys).alias("fav_rank"),
        pl.col("uh_hours_ago").min().over(keys).alias("user_last_view"),
        pl.col("fav_age").min().over(keys).alias("last_fav"),
        ((1+pl.col("uh_views").log1p()+2*pl.col("uh_fav"))/(1+pl.col("uh_hours_ago")/6).sqrt()).alias("seed_weight")))
    user_seg_cnt = b_uh.group_by(["user_id", "microcat_id", "region_id"]).agg(
        pl.len().cast(pl.Float32).alias("user_seg_items"),
        pl.col("user_last_view").first(), pl.col("last_fav").first(),
        (pl.col("uh_hours_ago")<=2).sum().alias("session_size"),
        pl.col("uh_fav").cast(pl.Int32).sum().alias("seg_favs")
    )

    cand_uh = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(b_uh, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .sort(["request_id", "uh_score","item_id"], descending=[False, True,False])
        .group_by("request_id")
        .head(85)
        .select(["request_id", "item_id"])
    )
    cand_i2i = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id"])
        .join(i2i_anchor.select(["anchor_item_id", "item_id"]), on="anchor_item_id", how="inner")
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(["request_id", "item_id"])
    )
    cand_u2i = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(
            u2i_pairs.select(["user_id", "microcat_id", "region_id", "item_id"]),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["request_id", "item_id"])
    )
    cand_svd_i2i = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id"])
        .join(svd_i2i_table, on="anchor_item_id", how="inner")
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(["request_id", "item_id"])
    )
    cand_svd_u2i = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(svd_u2i_table, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["request_id", "item_id"])
    )
    cand_reg = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(top_reg.select(["microcat_id", "region_id", "item_id"]), on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(["request_id", "item_id"])
    )
    cand_loc = (
        b_reqs.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "location_id"])
        .join(top_loc.select(["microcat_id", "location_id", "item_id"]), on=["microcat_id", "location_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(["request_id", "item_id"])
    )

    cands = pl.concat([cand_uh, cand_i2i, cand_u2i, cand_svd_i2i, cand_svd_u2i, cand_reg, cand_loc]).unique()

    f_svd_i = cand_svd_i2i.with_columns(pl.lit(1, dtype=pl.Int8).alias("is_from_svd_i2i"))
    f_svd_u = cand_svd_u2i.with_columns(pl.lit(1, dtype=pl.Int8).alias("is_from_svd_u2i"))

    anchor_stats = item_stats.select([
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("views_7d").alias("anchor_views_7d"),
        pl.col("msgs_7d").alias("anchor_msgs_7d"),
        pl.col("conv_msg_7d").alias("anchor_conv_msg_7d"),
        pl.col("pop_score").alias("anchor_pop_score"),
    ])

    df = (
        cands.join(
            b_reqs.select(
                ["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id", "location_id", "anchor_view_offset_us"]
            ).rename({"location_id": "anchor_loc"}),
            on="request_id",
            how="inner",
        )
        .join(cat.select(["item_id", "location_id"]).rename({"location_id": "item_loc"}), on="item_id", how="left")
        .join(
            b_uh.select([
                "user_id", "item_id", "uh_score", "uh_views", "uh_fav",
                "uh_hours_ago", "uh_first_hours_ago", "uh_revisit_span_h", "uh_last_ts", "uh_1d","uh_2h","fav_age","last_rank","fav_rank","seed_weight",
            ]),
            on=["user_id", "item_id"],
            how="left",
        )
        .join(
            i2i_anchor.select([
                "anchor_item_id", "item_id", "i2i_raw", "i2i_cos",
                "i2i_sess_cos", "i2i_msg_cos", "i2i_cnt", "i2i_rank","near_cos","after_cos","msg_cos",
            ]),
            on=["anchor_item_id", "item_id"],
            how="left",
        )
        .join(
            u2i_pairs.select(["user_id", "microcat_id", "region_id", "item_id", "u2i_score", "u2i_cnt", "u2i_rank","knn_max","knn_near","knn_msg"]),
            on=["user_id", "microcat_id", "region_id", "item_id"],
            how="left",
        )
        .join(f_svd_i, on=["request_id", "item_id"], how="left")
        .join(f_svd_u, on=["request_id", "item_id"], how="left")
        .join(item_stats, on="item_id", how="left")
        .join(anchor_stats, on="anchor_item_id", how="left")
        .join(user_stats, on="user_id", how="left")
        .join(user_seg_cnt, on=["user_id", "microcat_id", "region_id"], how="left")
        .join(user_loc_pref.rename({"location_id": "item_loc"}), on=["user_id", "item_loc"], how="left")
    )

    svd_u2i_dot, svd_i2i_cos = compute_svd_dot_features(
        df, u_sub_map, i_map, u_sub_factors_f16, i_factors_f16, i_norms
    )

    df = (
        df.with_columns([
            pl.Series("svd_u2i_dot", svd_u2i_dot),
            pl.Series("svd_i2i_cos", svd_i2i_cos),
        ])
        .with_columns([
            (pl.col("anchor_loc") == pl.col("item_loc")).cast(pl.Int8).fill_null(0).alias("same_location"),
            ((cutoff - pl.col("anchor_view_offset_us")) / US_PER_HOUR).cast(pl.Float32).alias("anchor_hours_ago"),
            ((pl.col("anchor_view_offset_us") - pl.col("uh_last_ts")).abs() / US_PER_HOUR)
            .cast(pl.Float32)
            .fill_null(9999.0)
            .alias("abs_hours_to_anchor"),
            (pl.col("uh_last_ts") < pl.col("anchor_view_offset_us")).cast(pl.Int8).fill_null(0).alias("uh_before_anchor"),
            pl.col("uh_score").fill_null(0.0),
            pl.col("uh_views").fill_null(0.0),
            pl.col("uh_fav").fill_null(0),
            pl.col("uh_hours_ago").fill_null(9999.0),
            pl.col("uh_first_hours_ago").fill_null(9999.0),
            pl.col("uh_revisit_span_h").fill_null(0.0),
            pl.col("i2i_raw").fill_null(0.0),
            pl.col("i2i_cos").fill_null(0.0),
            pl.col("i2i_sess_cos").fill_null(0.0),
            pl.col("i2i_msg_cos").fill_null(0.0),
            pl.col("i2i_cnt").fill_null(0.0),
            pl.col("i2i_rank").fill_null(999.0),
            pl.col("u2i_score").fill_null(0.0),
            pl.col("u2i_cnt").fill_null(0.0),
            pl.col("u2i_rank").fill_null(999.0),
            pl.col("is_from_svd_i2i").fill_null(0),
            pl.col("is_from_svd_u2i").fill_null(0),
            pl.col("views_7d").fill_null(0.0),
            pl.col("favs_7d").fill_null(0.0),
            pl.col("msgs_7d").fill_null(0.0),
            pl.col("views_1d").fill_null(0.0),
            pl.col("msgs_1d").fill_null(0.0),
            pl.col("item_hours_ago").fill_null(9999.0),
            pl.col("conv_msg_7d").fill_null(0.0),
            pl.col("conv_fav_7d").fill_null(0.0),
            pl.col("conv_msg_1d").fill_null(0.0),
            pl.col("pop_score").fill_null(0.0),
            pl.col("anchor_views_7d").fill_null(0.0),
            pl.col("anchor_msgs_7d").fill_null(0.0),
            pl.col("anchor_conv_msg_7d").fill_null(0.0),
            pl.col("anchor_pop_score").fill_null(0.0),
            pl.col("u_total_views").fill_null(0.0),
            pl.col("u_total_favs").fill_null(0.0),
            pl.col("u_total_msgs").fill_null(0.0),
            pl.col("user_seg_items").fill_null(0.0),
            pl.col("user_loc_share").fill_null(0.0),
        ])
        .with_columns([
            (pl.col("uh_score") > 0).cast(pl.Int8).alias("is_from_uh"),
            (pl.col("i2i_cos") > 0).cast(pl.Int8).alias("is_from_i2i"),
            (pl.col("u2i_score") > 0).cast(pl.Int8).alias("is_from_u2i"),
            (pl.col("pop_score") / (pl.col("anchor_pop_score") + 1.0)).cast(pl.Float32).alias("ratio_pop_to_anchor"),
            (pl.col("conv_msg_7d") / (pl.col("anchor_conv_msg_7d") + 1e-4)).cast(pl.Float32).alias("ratio_conv_to_anchor"),
            (pl.col("uh_score") / (pl.col("uh_score").max().over("request_id") + 1e-5)).cast(pl.Float32).alias("uh_rel"),
            (pl.col("i2i_cos") / (pl.col("i2i_cos").max().over("request_id") + 1e-5)).cast(pl.Float32).alias("i2i_rel"),
            (pl.col("u2i_score") / (pl.col("u2i_score").max().over("request_id") + 1e-5)).cast(pl.Float32).alias("u2i_rel"),
            (pl.col("svd_u2i_dot") / (pl.col("svd_u2i_dot").max().over("request_id").abs() + 1e-5))
            .cast(pl.Float32)
            .alias("svd_u2i_rel"),
            (pl.col("svd_i2i_cos") / (pl.col("svd_i2i_cos").max().over("request_id").abs() + 1e-5))
            .cast(pl.Float32)
            .alias("svd_i2i_rel"),
            pl.col("uh_score").rank("ordinal", descending=True).over("request_id").cast(pl.Float32).alias("uh_rank"),
            pl.col("pop_score").rank("ordinal", descending=True).over("request_id").cast(pl.Float32).alias("pop_rank_in_req"),
            pl.col("svd_u2i_dot").rank("ordinal", descending=True).over("request_id").cast(pl.Float32).alias("svd_u2i_rank"),
            pl.col("microcat_id").fill_null(-1).cast(pl.Int64),
            pl.col("region_id").fill_null(-1).cast(pl.Int64),
        ])
        .with_columns(
            (
                pl.col("is_from_uh")
                + pl.col("is_from_i2i")
                + pl.col("is_from_u2i")
                + pl.col("is_from_svd_i2i")
                + pl.col("is_from_svd_u2i")
            )
            .cast(pl.Int8)
            .alias("n_sources")
        )
        .drop(["anchor_loc", "item_loc", "anchor_view_offset_us", "uh_last_ts"])
    )

    c = pl.col
    df = df.with_columns(
        *[c(k).cast(pl.Float32).fill_null(9999) for k in ("fav_age","last_fav","user_last_view","last_rank","fav_rank","age_h")],
        *[c(k).cast(pl.Float32).fill_null(0) for k in ("views_2h","views_6h","favs_1d","events_1d","uh_1d","uh_2h","loc_recent","loc_fav","near_cos","after_cos","msg_cos","knn_max","knn_near","knn_msg","seed_weight","session_size","seg_favs")]
    ).with_columns(
        ((c("views_6h")+1)/(c("views_7d")+12)).alias("trend"),
        ((c("favs_1d")+0.5)/(c("views_1d")+6)).alias("fav_rate"),
        ((c("msgs_7d")+0.4)/(c("views_7d")+25)).alias("msg_rate"),
        (c("uh_hours_ago")-c("user_last_view")).alias("time_gap"),
        (c("fav_age")-c("last_fav")).alias("fav_gap"),
        (c("uh_hours_ago")-c("item_hours_ago")).alias("seen_gap"),
        (c("uh_views")/(c("views_7d")+1)).alias("repeat_rate"),
        (c("u_total_favs")/(c("u_total_views")+1)).alias("user_fav_share"),
        (c("uh_score")/(c("uh_score").sum().over("request_id")+0.01)).alias("uh_share")
    ).with_columns(*[c(k).rank("min",descending=True).over("request_id").cast(pl.Float32).alias(n)
        for k,n in [("knn_near","knn_rank"),("views_6h","rank_6h"),("msg_rate","rank_msg"),("fav_rate","rank_fav"),("loc_recent","rank_loc")]])
    df = df.join(cat.select("item_id","microcat_id","region_id"),on=["item_id","microcat_id","region_id"],how="semi")

    del b_uh, cand_uh, cand_i2i, cand_u2i, cand_svd_i2i, cand_svd_u2i, cand_reg, cand_loc, cands
    gc.collect()
    return df


def build_all_slices(hist: pl.LazyFrame, cat: pl.DataFrame, work_dir: str) -> None:
    """Собирает валидационный (-1) и обучающие (-2..-8) срезы с экономией ОЗУ через диск."""
    os.makedirs(work_dir, exist_ok=True)
    # Cache the CPU joins independently from the SVD stage.
    for prepare_only in (True, False):
        _slice_pass(hist, cat, work_dir, prepare_only)


def _slice_pass(hist, cat, work_dir, prepare_only):
    for name, cutoff_day, max_r, only_pos in SLICES:
        out_path = os.path.join(work_dir, f"{name}_v4.parquet")
        val_reqs_path = os.path.join(work_dir, "val_reqs.parquet")
        if os.path.exists(out_path) and (name != "val" or os.path.exists(val_reqs_path)):
            print(f"Пропускаю {name}: файл {out_path} уже существует.")
            continue

        tmp_dir = os.path.join(work_dir, "tmp_" + name)
        cutoff = cutoff_day * US_PER_DAY
        ready = os.path.join(tmp_dir, "ready")
        if not prepare_only:
            reqs = pl.read_parquet(os.path.join(tmp_dir, "requests.parquet"))
            prior_msgs = pl.read_parquet(os.path.join(tmp_dir, "prior.parquet"))
            print(f"SVD: {name}")
            _finish_slice(hist, cat, work_dir, tmp_dir, name, cutoff, reqs, prior_msgs, only_pos, out_path)
            continue
        if os.path.isfile(ready):
            continue
        print(f"\n=== Сборка {name} (cutoff = {cutoff_day} дн.) ===")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)
        cutoff = cutoff_day * US_PER_DAY

        reqs, prior_msgs = build_time_slice_requests(hist, cat, cutoff_day=cutoff_day, max_reqs=max_r)
        if name == "val":
            reqs.write_parquet(val_reqs_path)

        req_users = reqs.select("user_id").unique()

        # Стадия A: статистики + co-visitation -> сохраняем на диск и чистим RAM
        item_stats, top_reg, top_loc, user_stats, user_loc_pref, uh_all = prepare_user_and_item_stats(
            hist, cat, cutoff, req_users
        )
        b_uh_clean = uh_all.join(prior_msgs, on=["user_id", "item_id"], how="anti")
        keys = ["user_id", "microcat_id", "region_id"]
        user_seeds = choose_seeds(b_uh_clean, reqs)
        all_seeds = pl.concat([
            reqs.select([pl.col("anchor_item_id").alias("seed_id"), "microcat_id", "region_id"]),
            user_seeds.select([pl.col("item_id").alias("seed_id"), "microcat_id", "region_id"]),
        ]).unique()

        h14, item_deg = load_h14_and_deg(hist, cutoff)
        i2i_all = compute_covisit_for_seeds(all_seeds, h14, item_deg, cat, seed_chunk=3_000)
        del h14, item_deg, all_seeds, b_uh_clean
        gc.collect()

        i2i_anchor = i2i_all.rename({"seed_id": "anchor_item_id"})
        u2i_pairs = build_u2i_pairs(user_seeds, i2i_all, prior_msgs)
        del i2i_all, user_seeds

        item_stats.write_parquet(os.path.join(tmp_dir, "item_stats.parquet"))
        top_reg.write_parquet(os.path.join(tmp_dir, "top_reg.parquet"))
        top_loc.write_parquet(os.path.join(tmp_dir, "top_loc.parquet"))
        user_stats.write_parquet(os.path.join(tmp_dir, "user_stats.parquet"))
        user_loc_pref.write_parquet(os.path.join(tmp_dir, "user_loc_pref.parquet"))
        uh_all.write_parquet(os.path.join(tmp_dir, "uh_all.parquet"))
        i2i_anchor.write_parquet(os.path.join(tmp_dir, "i2i_anchor.parquet"))
        u2i_pairs.write_parquet(os.path.join(tmp_dir, "u2i_pairs.parquet"))

        del item_stats, top_reg, top_loc, user_stats, user_loc_pref, uh_all, i2i_anchor, u2i_pairs
        gc.collect()

        reqs.write_parquet(os.path.join(tmp_dir, "requests.parquet"))
        prior_msgs.write_parquet(os.path.join(tmp_dir, "prior.parquet"))
        with open(ready, "w") as flag:
            flag.write("ok")


def _finish_slice(hist, cat, work_dir, tmp_dir, name, cutoff, reqs, prior_msgs, only_pos, out_path):
    # Стадия B: офлайн TruncatedSVD на чистой памяти
    svd_prefix = os.path.join(tmp_dir, "svd")
    run_svd_stage_to_disk(hist, cat, cutoff, reqs, prior_msgs, svd_prefix, days=14, factors=32)

    # Стадия C: батчевая сборка признаков по 5 000 запросов
    item_stats = pl.read_parquet(os.path.join(tmp_dir, "item_stats.parquet"))
    top_reg = pl.read_parquet(os.path.join(tmp_dir, "top_reg.parquet"))
    top_loc = pl.read_parquet(os.path.join(tmp_dir, "top_loc.parquet"))
    user_stats = pl.read_parquet(os.path.join(tmp_dir, "user_stats.parquet"))
    user_loc_pref = pl.read_parquet(os.path.join(tmp_dir, "user_loc_pref.parquet"))
    uh_all = pl.read_parquet(os.path.join(tmp_dir, "uh_all.parquet"))
    i2i_anchor = pl.read_parquet(os.path.join(tmp_dir, "i2i_anchor.parquet"))
    u2i_pairs = pl.read_parquet(os.path.join(tmp_dir, "u2i_pairs.parquet"))
    svd_i2i_table = pl.read_parquet(f"{svd_prefix}_svd_i2i.parquet")
    svd_u2i_table = pl.read_parquet(f"{svd_prefix}_svd_u2i.parquet")
    u_sub_map = pl.read_parquet(f"{svd_prefix}_u_sub_map.parquet")
    i_map = pl.read_parquet(f"{svd_prefix}_i_map.parquet")
    u_sub_factors_f16 = np.load(f"{svd_prefix}_u_sub_factors.npy")
    i_factors_f16 = np.load(f"{svd_prefix}_i_factors_f16.npy")
    i_norms = np.load(f"{svd_prefix}_i_norms.npy")

    part_paths = []
    batch_sz = 5_000
    for idx, s in enumerate(range(0, reqs.height, batch_sz)):
        b_reqs = reqs.slice(s, batch_sz)
        df_part = assemble_features_for_batch(
            b_reqs, cat, prior_msgs, cutoff,
            item_stats, top_reg, top_loc, user_stats, user_loc_pref, uh_all,
            i2i_anchor, u2i_pairs, svd_i2i_table, svd_u2i_table,
            u_sub_map, i_map, u_sub_factors_f16, i_factors_f16, i_norms,
        )
        t_exp = (
            b_reqs.select(["request_id", "target_items"])
            .explode("target_items")
            .rename({"target_items": "item_id"})
            .with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
        )
        df_part = df_part.join(t_exp, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("label").fill_null(0)
        )
        if only_pos:
            pos_reqs = df_part.filter(pl.col("label") == 1).select("request_id").unique()
            df_part = df_part.join(pos_reqs, on="request_id", how="semi")
            # Sample negatives within each request, retaining all positives.
            df_part = df_part.filter((pl.col("label")==1) | (pl.struct("item_id","request_id").hash(seed=42).rank("ordinal").over("request_id") <= 86))
        if name != "val":
            df_part = df_part.with_columns((pl.lit(f"{name}_") + pl.col("request_id")).alias("request_id"))

        p_path = os.path.join(tmp_dir, f"part_{idx:03d}.parquet")
        df_part.write_parquet(p_path)
        part_paths.append(p_path)
        del df_part, t_exp
        gc.collect()

    del item_stats, top_reg, top_loc, user_stats, user_loc_pref, uh_all, i2i_anchor, u2i_pairs
    del svd_i2i_table, svd_u2i_table, u_sub_map, i_map, u_sub_factors_f16, i_factors_f16, i_norms
    gc.collect()

    pl.scan_parquet(part_paths).sink_parquet(out_path + ".partial")
    os.replace(out_path + ".partial", out_path)
    stats_out = (
        pl.scan_parquet(out_path)
        .select([pl.len().alias("rows"), pl.col("label").sum().alias("pos")])
        .collect(engine="streaming")
    )
    print(f"Сохранено {out_path}: {stats_out['rows'][0]:,} строк, позитивов: {stats_out['pos'][0]:,}")

    if name == "val":
        eval_candidate_pool_from_parquet(out_path, reqs)

    del reqs, prior_msgs
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    gc.collect()


