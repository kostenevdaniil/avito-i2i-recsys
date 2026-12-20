import os

US_PER_HOUR = 3_600 * 1_000_000
US_PER_DAY = 86_400 * 1_000_000

# Временные срезы для обучения и валидации: (имя, cutoff_day, max_reqs, only_pos)
SLICES = [
    ("val", -1, 25_000, False),
    *[(f"tr{day}", -day, 16000, True) for day in range(2, 9)],
]

FEATURES_NUM = [
    "same_location", "anchor_hours_ago", "abs_hours_to_anchor", "uh_before_anchor",
    "is_from_uh", "is_from_i2i", "is_from_u2i", "is_from_svd_i2i", "is_from_svd_u2i", "n_sources",
    "uh_score", "uh_rel", "uh_rank", "uh_views", "uh_fav", "uh_hours_ago", "uh_first_hours_ago", "uh_revisit_span_h",
    "i2i_raw", "i2i_cos", "i2i_sess_cos", "i2i_msg_cos", "i2i_rel", "i2i_cnt", "i2i_rank",
    "u2i_score", "u2i_rel", "u2i_cnt", "u2i_rank",
    "svd_u2i_dot", "svd_u2i_rel", "svd_u2i_rank", "svd_i2i_cos", "svd_i2i_rel",
    "views_7d", "favs_7d", "msgs_7d", "views_1d", "msgs_1d",
    "item_hours_ago", "conv_msg_7d", "conv_fav_7d", "conv_msg_1d", "pop_score", "pop_rank_in_req",
    "anchor_views_7d", "anchor_msgs_7d", "anchor_conv_msg_7d", "anchor_pop_score",
    "ratio_pop_to_anchor", "ratio_conv_to_anchor",
    "u_total_views", "u_total_favs", "u_total_msgs", "user_seg_items", "user_loc_share",
]

FEATURES_NUM += [
    "views_2h","views_6h","favs_1d","events_1d","age_h","trend","fav_rate","msg_rate",
    "uh_1d","uh_2h","fav_age","last_fav","last_rank","fav_rank","time_gap","fav_gap",
    "user_last_view","loc_recent","loc_fav","repeat_rate","near_cos","after_cos","msg_cos",
    "knn_max","knn_near","knn_msg","knn_rank","seed_weight","seen_gap","user_fav_share",
    "rank_6h","rank_msg","rank_fav","rank_loc","session_size","seg_favs","uh_share"
]

CAT_COLS = ["microcat_id", "region_id"]

DEVICE = "cpu"
GPU_ID = 0


def configure(device="auto", gpu_id=0):
    global DEVICE, GPU_ID
    selected = "cpu"
    if device in ("auto", "cuda"):
        try:
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            from catboost.utils import get_gpu_device_count
            if not 0 <= gpu_id < min(cp.cuda.runtime.getDeviceCount(), get_gpu_device_count()):
                raise ValueError(f"No usable CUDA device at index {gpu_id}")
            with cp.cuda.Device(gpu_id):
                # Exercise the sparse and dense libraries used by SVD before building slices.
                x = cp.eye(8, dtype=cp.float32)
                r = cp.linalg.qr(csr_matrix(x) @ x, mode="r")
                if not bool(cp.isfinite(cp.linalg.svd(r, compute_uv=False)).all()):
                    raise RuntimeError("CUDA SVD check failed")
            selected = "cuda"
        except Exception as exc:
            if device == "cuda":
                raise RuntimeError("CUDA unavailable. Check requirements-cuda.txt, driver and --gpu-id, or use --device cpu.") from exc
            print(f"CUDA unavailable ({exc}). Using CPU.")
    DEVICE, GPU_ID = selected, gpu_id
    return selected


def find_dataset_dir(explicit_dir=None):
    folder = explicit_dir or "public_dataset"
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = os.path.join(folder, name + ".parquet")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    return folder
