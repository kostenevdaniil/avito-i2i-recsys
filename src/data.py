import gc
import polars as pl

from src.config import US_PER_DAY, US_PER_HOUR


def hist_before(hist: pl.LazyFrame, cutoff: int) -> pl.LazyFrame:
    if cutoff == 0:
        return hist.filter(pl.col("event_time_offset_us") <= 0)
    return hist.filter(pl.col("event_time_offset_us") < cutoff)


def build_time_slice_requests(
    hist: pl.LazyFrame,
    cat: pl.DataFrame,
    cutoff_day: int,
    max_reqs: int = 25_000,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Строит запросы в окне [cutoff - 0.25d, cutoff) и таргеты в [cutoff, cutoff + 1d)."""
    cutoff = cutoff_day * US_PER_DAY
    req_start = int((cutoff_day - 0.25) * US_PER_DAY)
    target_end = (cutoff_day + 1) * US_PER_DAY

    msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") >= cutoff)
            & (pl.col("event_time_offset_us") < target_end)
            & (pl.col("event_type") == "first_text_message")
        )
        .select(["user_id", "item_id"])
        .unique()
        .collect(engine="streaming")
        .join(cat.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="inner")
    )
    target_users = msgs.select("user_id").unique()

    reqs_raw = (
        hist.filter(
            (pl.col("event_time_offset_us") >= req_start)
            & (pl.col("event_time_offset_us") < cutoff)
            & (pl.col("event_type") == "view")
        )
        .join(target_users.lazy(), on="user_id", how="semi")
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"))
        .collect(engine="streaming")
        .rename({"item_id": "anchor_item_id"})
        .join(
            cat.select(["item_id", "microcat_id", "region_id", "location_id"]),
            left_on="anchor_item_id",
            right_on="item_id",
            how="inner",
        )
    )

    prior_msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") < cutoff)
            & (pl.col("event_type") == "first_text_message")
        )
        .join(target_users.lazy(), on="user_id", how="semi")
        .select(["user_id", "item_id"])
        .unique()
        .collect(engine="streaming")
    )

    msgs_clean = msgs.join(prior_msgs, on=["user_id", "item_id"], how="anti")
    pairs = (
        reqs_raw.join(msgs_clean, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
    )
    targets = pairs.group_by(["user_id", "anchor_item_id"]).agg(pl.col("item_id").alias("target_items"))

    reqs = (
        reqs_raw.join(targets, on=["user_id", "anchor_item_id"], how="inner")
        .with_columns(
            ("r_" + pl.col("user_id").cast(pl.String) + "_" + pl.col("anchor_item_id").cast(pl.String))
            .alias("request_id")
        )
    )
    if reqs.height > max_reqs:
        reqs = reqs.sort("request_id").sample(n=max_reqs, seed=42 + abs(cutoff_day))

    return reqs, prior_msgs


def prepare_user_and_item_stats(
    hist: pl.LazyFrame,
    cat: pl.DataFrame,
    cutoff: int,
    req_users: pl.DataFrame,
):
    """Считает статистики объявлений, популярность по сегментам и историю пользователей до cutoff."""
    h_pre = hist_before(hist, cutoff)

    item_stats = (
        h_pre.filter(pl.col("event_time_offset_us") >= cutoff - 7 * US_PER_DAY)
        .group_by("item_id")
        .agg([
            ((pl.col("event_type")=="view") & (pl.col("event_time_offset_us")>=cutoff-2*US_PER_HOUR)).sum().cast(pl.Float32).alias("views_2h"),
            ((pl.col("event_type")=="view") & (pl.col("event_time_offset_us")>=cutoff-6*US_PER_HOUR)).sum().cast(pl.Float32).alias("views_6h"),
            ((pl.col("event_type")=="favorite") & (pl.col("event_time_offset_us")>=cutoff-US_PER_DAY)).sum().cast(pl.Float32).alias("favs_1d"),
            (pl.col("event_time_offset_us")>=cutoff-US_PER_DAY).sum().cast(pl.Float32).alias("events_1d"),
            ((cutoff-pl.col("event_time_offset_us").min())/US_PER_HOUR).cast(pl.Float32).alias("age_h"),
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("views_7d"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("favs_7d"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Float32).alias("msgs_7d"),
            ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= cutoff - US_PER_DAY))
            .sum().cast(pl.Float32).alias("views_1d"),
            ((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") >= cutoff - US_PER_DAY))
            .sum().cast(pl.Float32).alias("msgs_1d"),
            ((cutoff - pl.col("event_time_offset_us").max()) / US_PER_HOUR).cast(pl.Float32).alias("item_hours_ago"),
        ])
        .collect(engine="streaming")
        .with_columns([
            (pl.col("msgs_7d") / (pl.col("views_7d") + 5.0)).cast(pl.Float32).alias("conv_msg_7d"),
            (pl.col("favs_7d") / (pl.col("views_7d") + 5.0)).cast(pl.Float32).alias("conv_fav_7d"),
            (pl.col("msgs_1d") / (pl.col("views_1d") + 3.0)).cast(pl.Float32).alias("conv_msg_1d"),
            (pl.col("msgs_7d") * 5.0 + pl.col("favs_7d") * 2.0 + pl.col("views_7d") * 0.3)
            .cast(pl.Float32).alias("pop_score"),
        ])
    )

    cat_pop = item_stats.select(["item_id", "pop_score"]).join(cat, on="item_id", how="inner")
    top_reg = cat_pop.sort(["pop_score","item_id"], descending=[True,False]).group_by(["microcat_id", "region_id"]).head(25)
    top_loc = cat_pop.sort(["pop_score","item_id"], descending=[True,False]).group_by(["microcat_id", "location_id"]).head(25)
    del cat_pop
    gc.collect()

    h_users = h_pre.join(req_users.lazy(), on="user_id", how="semi")

    user_stats = (
        h_users.group_by("user_id")
        .agg([
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("u_total_views"),
            (pl.col("event_type") == "favorite").sum().cast(pl.Float32).alias("u_total_favs"),
            (pl.col("event_type") == "first_text_message").sum().cast(pl.Float32).alias("u_total_msgs"),
            pl.len().cast(pl.Float32).alias("u_all_cnt"),
        ])
        .collect(engine="streaming")
    )

    user_loc_pref = (
        h_users.group_by(["user_id", "location_id"])
        .agg(pl.len().cast(pl.Float32).alias("u_loc_cnt"))
        .collect(engine="streaming")
        .join(user_stats.select(["user_id", "u_all_cnt"]), on="user_id", how="left")
        .with_columns((pl.col("u_loc_cnt") / (pl.col("u_all_cnt") + 1.0)).cast(pl.Float32).alias("user_loc_share"))
        .select(["user_id", "location_id", "user_loc_share"])
    )
    user_stats = user_stats.drop("u_all_cnt")

    uh = (
        h_users.with_columns([
            pl.when(pl.col("event_type") == "favorite").then(3.5)
            .when(pl.col("event_type") == "view").then(1.0)
            .otherwise(0.0)
            .alias("ev_w"),
            (1.0 / (1.0 + (cutoff - pl.col("event_time_offset_us")) / (US_PER_DAY * 1.5))).alias("time_w"),
        ])
        .group_by(["user_id", "item_id"])
        .agg([
            (pl.col("event_time_offset_us") >= cutoff-US_PER_DAY).sum().cast(pl.Float32).alias("uh_1d"),
            (pl.col("event_time_offset_us") >= cutoff-2*US_PER_HOUR).sum().cast(pl.Float32).alias("uh_2h"),
            ((cutoff-pl.when(pl.col("event_type")=="favorite").then(pl.col("event_time_offset_us")).max())/US_PER_HOUR).cast(pl.Float32).alias("fav_age"),
            (pl.col("ev_w") * pl.col("time_w")).sum().cast(pl.Float32).alias("uh_score"),
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("uh_views"),
            (pl.col("event_type") == "favorite").any().cast(pl.Int8).alias("uh_fav"),
            pl.col("event_time_offset_us").max().alias("uh_last_ts"),
            ((cutoff - pl.col("event_time_offset_us").max()) / US_PER_HOUR).cast(pl.Float32).alias("uh_hours_ago"),
            ((cutoff - pl.col("event_time_offset_us").min()) / US_PER_HOUR).cast(pl.Float32).alias("uh_first_hours_ago"),
        ])
        .collect(engine="streaming")
        .with_columns(
            (pl.col("uh_first_hours_ago") - pl.col("uh_hours_ago")).cast(pl.Float32).alias("uh_revisit_span_h")
        )
        .join(cat.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="inner")
    )

    loc_keys = ["user_id","location_id"]
    uh = (uh.join(cat.select("item_id","location_id"),on="item_id")
          .with_columns((pl.col("uh_hours_ago")<12).sum().over(loc_keys).cast(pl.Float32).alias("loc_recent"),
                        pl.col("uh_fav").cast(pl.Int32).sum().over(loc_keys).cast(pl.Float32).alias("loc_fav")))
    user_loc_pref = user_loc_pref.join(uh.select(*loc_keys,"loc_recent","loc_fav").unique(loc_keys),on=loc_keys,how="left")
    uh = uh.drop("location_id","loc_recent","loc_fav")
    return item_stats, top_reg, top_loc, user_stats, user_loc_pref, uh


def load_h14_and_deg(hist: pl.LazyFrame, cutoff: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Загружает взаимодействия за последние 14 дней до cutoff и степени вершин (item_deg)."""
    h14 = (
        hist_before(hist, cutoff)
        .filter(pl.col("event_time_offset_us") >= cutoff - 14 * US_PER_DAY)
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(5.0)
            .when(pl.col("event_type") == "favorite").then(3.0)
            .otherwise(1.0)
            .alias("w")
        )
        .group_by(["user_id", "item_id", "microcat_id", "region_id"])
        .agg([
            pl.col("w").max().cast(pl.Float32).alias("w"),
            pl.col("event_time_offset_us").max().alias("ts"),
        ])
        .collect(engine="streaming")
    )
    item_deg = h14.group_by("item_id").agg(pl.len().cast(pl.Float32).alias("deg"))
    return h14, item_deg
