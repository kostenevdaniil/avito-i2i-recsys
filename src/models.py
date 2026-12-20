import gc
import json
import os
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from src.candidates import choose_seeds, build_u2i_pairs, compute_covisit_for_seeds, run_svd_stage_to_disk
from src import config
from src.config import CAT_COLS, FEATURES_NUM
from src.data import hist_before, load_h14_and_deg, prepare_user_and_item_stats
from src.features import assemble_features_for_batch
from src.metrics import calc_metrics, validate_submission, zscore_per_request


def to_cb_df(df: pl.DataFrame) -> pd.DataFrame:
    return (
        df.select([
            *[pl.col(c).cast(pl.Float32) for c in FEATURES_NUM],
            *[pl.col(c).fill_null(-1).cast(pl.Int64).cast(pl.String) for c in CAT_COLS],
        ])
        .to_pandas()
    )


def train_and_evaluate(work_dir: str, iterations: int = 1000) -> tuple[float, float]:
    cb_device = ({"task_type": "GPU", "devices": str(config.GPU_ID)}
                 if config.DEVICE == "cuda" else {"task_type": "CPU"})
    print("CatBoost device:", cb_device)

    train_df = pl.concat([pl.read_parquet(os.path.join(work_dir,f"tr{i}_v4.parquet")) for i in range(2,9)]).sort(["request_id","item_id"])
    val_df = pl.read_parquet(os.path.join(work_dir, "val_v4.parquet")).sort(["request_id","item_id"])
    val_pos_df = (
        val_df.join(val_df.filter(pl.col("label") == 1).select("request_id").unique(), on="request_id", how="semi")
        .sort(["request_id","item_id"])
    )

    print(f"Train: {train_df.height:,} | Val: {val_df.height:,}")
    y_tr = train_df["label"].to_numpy()
    y_va = val_pos_df["label"].to_numpy()
    y_vp = val_pos_df["label"].to_numpy()
    gid_tr = train_df["request_id"].to_numpy()
    gid_vp = val_pos_df["request_id"].to_numpy()
    gid_va = gid_vp

    tr_cb = to_cb_df(train_df)
    del val_df
    va_cb = vp_cb = to_cb_df(val_pos_df)
    del train_df, val_pos_df
    gc.collect()

    print("\n1/2: CatBoostClassifier")
    cb_clf = CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.05,
        depth=7,
        border_count=64,
        train_dir=os.path.join(work_dir, "catboost_info"),
        eval_metric="AUC",
        cat_features=CAT_COLS,
        **cb_device,
        random_seed=42,
        verbose=100,
    )
    cb_clf.fit(tr_cb, y_tr, eval_set=(va_cb, y_va), early_stopping_rounds=85)
    cb_clf.save_model(os.path.join(work_dir, "cb_clf_v4.cbm"))
    del cb_clf
    gc.collect()

    print("\n2/2: CatBoostRanker (YetiRank)")
    tr_pool = Pool(data=tr_cb, label=y_tr, group_id=gid_tr, cat_features=CAT_COLS)
    vp_pool = Pool(data=vp_cb, label=y_vp, group_id=gid_vp, cat_features=CAT_COLS)
    va_pool = vp_pool
    del tr_cb, va_cb, vp_cb
    gc.collect()

    cb_rank = CatBoostRanker(
        loss_function="YetiRank",
        **cb_device,
        eval_metric="NDCG:top=10",
        iterations=iterations,
        learning_rate=0.05,
        depth=7,
        border_count=64,
        train_dir=os.path.join(work_dir, "catboost_info"),
        random_seed=42,
        verbose=100,
    )
    cb_rank.fit(tr_pool, eval_set=vp_pool, early_stopping_rounds=85)
    cb_rank.save_model(os.path.join(work_dir, "cb_rank_v4.cbm"))

    del cb_rank, tr_pool, vp_pool, va_pool, y_tr, y_va, y_vp, gid_tr, gid_vp, gid_va
    gc.collect()

    # Оценка и подбор весов ансамбля на Val
    # Score the complete validation set, including requests with no retrieved positives.
    cb_clf = CatBoostClassifier().load_model(os.path.join(work_dir, "cb_clf_v4.cbm"))
    cb_rank = CatBoostRanker().load_model(os.path.join(work_dir, "cb_rank_v4.cbm"))
    val_full = pl.read_parquet(os.path.join(work_dir, "val_v4.parquet")).sort(["request_id","item_id"])
    clf_parts, rank_parts = [], []
    for batch in val_full.iter_slices(400000):
        val_x = to_cb_df(batch)
        clf_parts.append(cb_clf.predict_proba(val_x)[:,1].astype(np.float32))
        rank_parts.append(cb_rank.predict(val_x).astype(np.float32))
    np.save(os.path.join(work_dir,"p_cb_c.npy"),np.concatenate(clf_parts))
    np.save(os.path.join(work_dir,"p_cb_r.npy"),np.concatenate(rank_parts))
    val_ids = val_full.select("request_id","item_id")
    del val_full, val_x, clf_parts, rank_parts
    # ids already aligned with predictions
    val_reqs = pl.read_parquet(os.path.join(work_dir, "val_reqs.parquet"))

    p_cb_c = np.load(os.path.join(work_dir, "p_cb_c.npy"))
    p_cb_r = np.load(os.path.join(work_dir, "p_cb_r.npy"))

    req_id_col = val_ids["request_id"]
    z_cb_c = zscore_per_request(req_id_col, p_cb_c)
    z_cb_r = zscore_per_request(req_id_col, p_cb_r)

    def _eval_scores(scores: np.ndarray, title: str) -> float:
        preds_df = (
            val_ids.with_columns(pl.Series("pred", scores))
            .sort(["request_id", "pred","item_id"], descending=[False, True,False])
            .group_by("request_id")
            .agg(pl.col("item_id").head(100).alias("pred_items"))
        )
        ndcg, rec = calc_metrics(preds_df, val_reqs)
        print(f"{title:42s} | NDCG@10: {ndcg:.5f} | Recall@100: {rec:.5f}")
        return ndcg

    print("\nРезультаты отдельных моделей на Val:")
    _eval_scores(p_cb_c, "CatBoostClassifier")
    _eval_scores(p_cb_r, "CatBoostRanker (YetiRank)")

    best_w = (0.5, 0.5)
    best_ndcg = -1.0

    print("\nПодбор весов ансамбля (per-request z-score):")
    for i in range(11):
        w = (i / 10, (10 - i) / 10)
        blend = w[0] * z_cb_c + w[1] * z_cb_r
        ndcg = _eval_scores(blend, f"Weights {w}")
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_w = w

    print(f"\nЛучшие веса: {best_w} -> Val NDCG@10 = {best_ndcg:.5f}")
    with open(os.path.join(work_dir, "catboost_weights.json"), "w", encoding="utf-8") as f:
        json.dump({"weights": list(best_w), "val_ndcg10": best_ndcg}, f, indent=2)

    return best_w


def load_saved_weights(work_dir: str) -> tuple[float, float]:
    w_path = os.path.join(work_dir, "catboost_weights.json")
    if os.path.exists(w_path):
        with open(w_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return tuple(data["weights"])
    raise FileNotFoundError(w_path)


def run_inference_pipeline(
    hist: pl.LazyFrame,
    cat: pl.DataFrame,
    req_test: pl.DataFrame,
    req_extra: pl.DataFrame,
    work_dir: str,
    out_dir: str,
    weights: tuple[float, float] | None = None,
    batch_size: int = 15_000,
) -> None:
    """Генерирует и валидирует answer.csv и answer_extra.csv по обученным моделям."""
    os.makedirs(out_dir, exist_ok=True)
    if weights is None:
        weights = load_saved_weights(work_dir)
    print(f"\nЗапуск инференса с весами ансамбля: {weights}")


    cb_clf_m = CatBoostClassifier()
    cb_clf_m.load_model(os.path.join(work_dir, "cb_clf_v4.cbm"))

    cb_rank_m = CatBoostRanker()
    cb_rank_m.load_model(os.path.join(work_dir, "cb_rank_v4.cbm"))

    all_test_users = pl.concat([req_test.select("user_id"), req_extra.select("user_id")]).unique()
    all_test_reqs_meta = (
        pl.concat([req_test, req_extra])
        .unique(subset=["request_id"])
        .join(
            cat.select(["item_id", "microcat_id", "region_id", "location_id"]),
            left_on="anchor_item_id",
            right_on="item_id",
            how="left",
        )
    )

    t_prior_msgs = (
        hist_before(hist, 0)
        .filter(pl.col("event_type") == "first_text_message")
        .join(all_test_users.lazy(), on="user_id", how="semi")
        .select(["user_id", "item_id"])
        .unique()
        .collect(engine="streaming")
    )

    print("1/4: Обучаем оффлайн TruncatedSVD (cutoff = 0) и сохраняем кандидатов/факторы на диск.")
    test_svd_prefix = os.path.join(work_dir, "test_svd")
    if not os.path.isfile(test_svd_prefix+"_i_norms.npy"):
        run_svd_stage_to_disk(hist, cat, 0, all_test_reqs_meta, t_prior_msgs, test_svd_prefix, days=14, factors=32)
    gc.collect()

    print("2/4: Считаем статистики объявлений и историю пользователей (cutoff = 0).")
    t_item_stats, t_top_reg, t_top_loc, t_user_stats, t_user_loc_pref, t_uh_all = prepare_user_and_item_stats(
        hist, cat, 0, all_test_users
    )
    t_svd_i2i = pl.read_parquet(f"{test_svd_prefix}_svd_i2i.parquet")
    t_svd_u2i = pl.read_parquet(f"{test_svd_prefix}_svd_u2i.parquet")
    t_u_sub_map = pl.read_parquet(f"{test_svd_prefix}_u_sub_map.parquet")
    t_i_map = pl.read_parquet(f"{test_svd_prefix}_i_map.parquet")
    t_u_sub_factors_f16 = np.load(f"{test_svd_prefix}_u_sub_factors.npy")
    t_i_factors_f16 = np.load(f"{test_svd_prefix}_i_factors_f16.npy")
    t_i_norms = np.load(f"{test_svd_prefix}_i_norms.npy")

    print("3/4: Загружаем h14 для co-visitation.")
    t_h14, t_item_deg = load_h14_and_deg(hist, 0)

    keys = ["user_id", "microcat_id", "region_id"]
    reqs = all_test_reqs_meta
    seeds = choose_seeds(t_uh_all.join(t_prior_msgs,on=["user_id","item_id"],how="anti"),reqs)
    seed_ids = pl.concat([
        reqs.select(pl.col("anchor_item_id").alias("seed_id"), "microcat_id", "region_id"),
        seeds.select(pl.col("item_id").alias("seed_id"), "microcat_id", "region_id")
    ]).unique()
    neighbors = compute_covisit_for_seeds(seed_ids, t_h14, t_item_deg, cat)
    del t_h14, t_item_deg, seed_ids
    gc.collect()

    def _predict_to_csv(reqs_raw: pl.DataFrame, out_csv_path: str) -> None:
        parts = []
        n_total = reqs.height
        for start in range(0, n_total, batch_size):
            b_reqs = reqs.slice(start, batch_size)
            user_seeds = seeds.join(b_reqs.select(keys).unique(), on=keys, how="semi")
            i2i_anchor = (neighbors.join(b_reqs.select(pl.col("anchor_item_id").alias("seed_id")),
                                         on="seed_id", how="semi").rename({"seed_id":"anchor_item_id"}))
            related = neighbors.join(user_seeds.select(pl.col("item_id").alias("seed_id")), on="seed_id", how="semi")
            u2i_pairs = build_u2i_pairs(user_seeds, related, t_prior_msgs)
            del related, user_seeds

            df = assemble_features_for_batch(
                b_reqs, cat, t_prior_msgs, 0,
                t_item_stats, t_top_reg, t_top_loc, t_user_stats, t_user_loc_pref, t_uh_all,
                i2i_anchor, u2i_pairs, t_svd_i2i, t_svd_u2i,
                t_u_sub_map, t_i_map, t_u_sub_factors_f16, t_i_factors_f16, t_i_norms,
            ).sort(["request_id","item_id"])


            cb_df = to_cb_df(df)
            p3 = cb_clf_m.predict_proba(cb_df)[:, 1]
            p4 = cb_rank_m.predict(Pool(data=cb_df, group_id=df["request_id"].to_numpy(), cat_features=CAT_COLS))

            req_col = df["request_id"]
            score = (
                weights[0] * zscore_per_request(req_col, p3)
                + weights[1] * zscore_per_request(req_col, p4)
            )

            top10 = (
                df.select(["request_id", "item_id", "microcat_id", "region_id"])
                .with_columns(pl.Series("score", score))
                .join(cat.select("item_id", "microcat_id", "region_id"),
                      on=["item_id", "microcat_id", "region_id"], how="semi")
                .select("request_id", "item_id", "score")
                .sort(["request_id", "score","item_id"], descending=[False, True,False])
                .group_by("request_id")
                .agg(pl.col("item_id").head(10).cast(pl.String).str.join(" ").alias("item_ids"))
            )
            parts.append(top10)
            del i2i_anchor, u2i_pairs, df, cb_df, p3, p4, score
            gc.collect()
            print(f"  [{os.path.basename(out_csv_path)}] готово {min(start + batch_size, n_total):,} / {n_total:,}")

        result = (
            reqs_raw.select(["request_id"])
            .join(pl.concat(parts), on="request_id", how="left", maintain_order="left")
            .with_columns(pl.col("item_ids").fill_null(""))
        )
        result.write_csv(out_csv_path)
        size_mb = os.path.getsize(out_csv_path) / (1024 * 1024)
        print(f"Сохранено: {out_csv_path} | строк: {result.height:,} | размер: {size_mb:.2f} МБ\n")

    print("4/4: Запускаем батчевый инференс.")
    answer_path = os.path.join(out_dir, "answer.csv")
    answer_extra_path = os.path.join(out_dir, "answer_extra.csv")
    _predict_to_csv(req_extra, answer_extra_path)
    extra = pl.read_csv(answer_extra_path, schema_overrides={"request_id": pl.String,"item_ids": pl.String})
    (req_test.select("request_id").join(extra, on="request_id", how="left", maintain_order="left")
     .with_columns(pl.col("item_ids").fill_null("")).write_csv(answer_path))

    print("=== Проверка сабмитов ===")
    validate_submission(answer_path, req_test, cat, t_prior_msgs, max_mb=5.0)
    validate_submission(answer_extra_path, req_extra, cat, t_prior_msgs, max_mb=None)

