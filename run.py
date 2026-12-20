import argparse
import os
import polars as pl

from src.config import US_PER_DAY, find_dataset_dir, configure
from src.features import build_all_slices
from src.models import run_inference_pipeline, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Двухстадийная i2i-рекомендательная система объявлений")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Путь к папке с catalog.parquet, history.parquet, requests.parquet и requests_extra.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Папка для сохранения answer.csv и answer_extra.csv (по умолчанию ./output)",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Папка для промежуточных parquet-срезов и весов моделей",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=6000,
        help="Размер батча запросов на инференсе (по умолчанию 6000)",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="По умолчанию CUDA при доступности, иначе CPU")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--skip-slices", action="store_true", help="Пропустить сборку train/val срезов")
    parser.add_argument("--skip-train", action="store_true", help="Пропустить обучение и сразу перейти к инференсу")
    parser.add_argument("--skip-infer", action="store_true", help="Остановиться после валидации без инференса")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = find_dataset_dir(args.data_dir)

    device = configure(args.device, args.gpu_id)
    if args.batch_size < 1 or args.iterations < 1:
        raise ValueError("Batch size and iterations must be positive")
    out_dir = args.out_dir or "./output"

    work_dir = args.work_dir or os.path.join(out_dir, "work_recsys")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)

    print(f"data_dir: {data_dir}")
    print(f"out_dir:  {out_dir}")
    print(f"work_dir: {work_dir}")
    print(f"Device:   {device}")

    cat = pl.read_parquet(os.path.join(data_dir, "catalog.parquet"))
    hist = pl.scan_parquet(os.path.join(data_dir, "history.parquet"))
    req_test = pl.read_parquet(os.path.join(data_dir, "requests.parquet"))
    req_extra = pl.read_parquet(os.path.join(data_dir, "requests_extra.parquet"))

    print(
        f"catalog: {cat.height:,} | requests: {req_test.height:,} | requests_extra: {req_extra.height:,}"
    )
    hist_range = hist.select([
        pl.len().alias("n_rows"),
        (pl.col("event_time_offset_us").min() / US_PER_DAY).alias("min_day"),
        (pl.col("event_time_offset_us").max() / US_PER_DAY).alias("max_day"),
    ]).collect(engine="streaming")
    print(hist_range)

    if not args.skip_slices:
        build_all_slices(hist, cat, work_dir)

    best_w = None
    if not args.skip_train:
        best_w = train_and_evaluate(work_dir, args.iterations)

    if not args.skip_infer:
        run_inference_pipeline(
            hist=hist,
            cat=cat,
            req_test=req_test,
            req_extra=req_extra,
            work_dir=work_dir,
            out_dir=out_dir,
            weights=best_w,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
