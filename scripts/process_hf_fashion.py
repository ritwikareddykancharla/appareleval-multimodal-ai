#!/usr/bin/env python3
"""Process all 44,072 real fashion SKUs from ashraq/fashion-product-images-small Parquet shards.

1. Uses DuckDB over the 2 Parquet shards (271.5 MB) to compute exact corpus rollups across
   gender, masterCategory, subCategory, articleType, baseColour, season, usage, and year.
2. Extracts 24 diverse real fashion garment JPEG thumbnails (<8 KB each) into web/thumbs/
   and computes exact foreground RGB & CIELAB (L*, a*, b*) dominant garment colors from
   the actual Hugging Face image pixels!
3. Writes compact JSON catalog + corpus rollup to appareleval/catalog_data.json for instant
   Lambda / local server startup (never committing raw Parquet shards to git).
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from appareleval.color_metrics import extract_dominant_garment_rgb, rgb_to_hex

PARQUET_DIR = ROOT / "data" / "hf_parquet" / "fashion" / "data"
THUMBS_DIR = ROOT / "web" / "thumbs"
OUT_JSON = ROOT / "appareleval" / "catalog_data.json"


def _extract_image_bytes(img_cell) -> bytes | None:
    if img_cell is None:
        return None
    if isinstance(img_cell, dict) and img_cell.get("bytes"):
        return bytes(img_cell["bytes"])
    if isinstance(img_cell, (bytes, bytearray)):
        return bytes(img_cell)
    return None


def main() -> None:
    t0 = time.perf_counter()
    parquet_files = sorted(PARQUET_DIR.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet shards found in {PARQUET_DIR}")

    total_bytes = sum(p.stat().st_size for p in parquet_files)
    glob_expr = str(PARQUET_DIR / "*.parquet")

    con = duckdb.connect(":memory:")
    t_sql0 = time.perf_counter()

    total_skus = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{glob_expr}')").fetchone()[0])

    def top_counts(col: str, limit: int = 12) -> list[dict[str, object]]:
        rows = con.execute(
            f"""
            SELECT COALESCE(NULLIF(TRIM(CAST({col} AS VARCHAR)), ''), 'Unspecified') AS val,
                   COUNT(*) AS cnt
            FROM read_parquet('{glob_expr}')
            GROUP BY 1
            ORDER BY cnt DESC
            LIMIT {limit}
            """
        ).fetchall()
        return [
            {"label": str(r[0]), "count": int(r[1]), "pct": round(int(r[1]) * 100.0 / total_skus, 2)}
            for r in rows
        ]

    gender_dist = top_counts("gender", 8)
    master_dist = top_counts("masterCategory", 10)
    sub_dist = top_counts("subCategory", 12)
    article_dist = top_counts("articleType", 14)
    color_dist = top_counts("baseColour", 14)
    season_dist = top_counts("season", 8)
    usage_dist = top_counts("usage", 10)

    distinct_stats = con.execute(
        f"""
        SELECT
            COUNT(DISTINCT articleType) AS article_types,
            COUNT(DISTINCT baseColour) AS base_colours,
            COUNT(DISTINCT subCategory) AS sub_categories,
            COUNT(DISTINCT masterCategory) AS master_categories,
            MIN(CAST(year AS INT)) AS min_year,
            MAX(CAST(year AS INT)) AS max_year
        FROM read_parquet('{glob_expr}')
        WHERE year IS NOT NULL
        """
    ).fetchone()
    t_sql1 = time.perf_counter()

    # Select 24 diverse real fashion SKUs spanning Apparel, Footwear, Accessories, Men/Women, vibrant dyes
    target_queries = [
        ("Apparel", "Tshirts", "Men", "Blue"),
        ("Apparel", "Shirts", "Men", "Navy Blue"),
        ("Apparel", "Dresses", "Women", "Red"),
        ("Apparel", "Jackets", "Men", "Black"),
        ("Apparel", "Kurtas", "Women", "Green"),
        ("Apparel", "Tops", "Women", "Pink"),
        ("Apparel", "Jeans", "Men", "Blue"),
        ("Apparel", "Sweatshirts", "Men", "Grey"),
        ("Apparel", "Sweaters", "Women", "Purple"),
        ("Apparel", "Tshirts", "Women", "Yellow"),
        ("Apparel", "Shirts", "Women", "White"),
        ("Apparel", "Trousers", "Men", "Beige"),
        ("Footwear", "Sports Shoes", "Men", "Blue"),
        ("Footwear", "Casual Shoes", "Men", "Brown"),
        ("Footwear", "Heels", "Women", "Red"),
        ("Footwear", "Flats", "Women", "Gold"),
        ("Footwear", "Formal Shoes", "Men", "Black"),
        ("Footwear", "Sports Shoes", "Women", "Pink"),
        ("Accessories", "Watches", "Men", "Silver"),
        ("Accessories", "Handbags", "Women", "Brown"),
        ("Accessories", "Backpacks", "Unisex", "Black"),
        ("Accessories", "Sunglasses", "Unisex", "Black"),
        ("Accessories", "Belts", "Men", "Brown"),
        ("Accessories", "Caps", "Men", "Red"),
    ]

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    for old in THUMBS_DIR.glob("*.jpg"):
        old.unlink()

    # Load shard tables via pyarrow for reliable struct image bytes access
    selected_skus: list[dict[str, object]] = []
    used_ids: set[int] = set()

    # Read first shard metadata & rows via pyarrow (fast, ~22k rows in shard 0 + ~22k in shard 1)
    all_rows_meta = []
    shard_tables = []
    for pf in parquet_files:
        tbl = pq.read_table(pf)
        shard_tables.append(tbl)

    def find_match(master_cat: str, article: str, gender: str, color: str):
        for pass_level in (0, 1, 2):
            for tbl in shard_tables:
                ids = tbl["id"].to_pylist()
                masters = tbl["masterCategory"].to_pylist()
                subs = tbl["subCategory"].to_pylist()
                articles = tbl["articleType"].to_pylist()
                genders = tbl["gender"].to_pylist()
                colours = tbl["baseColour"].to_pylist()
                seasons = tbl["season"].to_pylist()
                years = tbl["year"].to_pylist()
                usages = tbl["usage"].to_pylist()
                names = tbl["productDisplayName"].to_pylist()
                images = tbl["image"]

                for idx in range(len(ids)):
                    sku_id = int(ids[idx])
                    if sku_id in used_ids:
                        continue
                    if masters[idx] != master_cat:
                        continue
                    if articles[idx] != article:
                        continue
                    if pass_level == 0 and (genders[idx] != gender or colours[idx] != color):
                        continue
                    if pass_level == 1 and colours[idx] != color:
                        continue
                    img_bytes = _extract_image_bytes(images[idx].as_py())
                    if not img_bytes:
                        continue
                    return {
                        "id": sku_id,
                        "gender": str(genders[idx] or "Unisex"),
                        "masterCategory": str(masters[idx] or "Apparel"),
                        "subCategory": str(subs[idx] or "Topwear"),
                        "articleType": str(articles[idx] or article),
                        "baseColour": str(colours[idx] or color),
                        "season": str(seasons[idx] or "Fall"),
                        "year": int(years[idx]) if years[idx] is not None else 2012,
                        "usage": str(usages[idx] or "Casual"),
                        "productDisplayName": str(names[idx] or f"{color} {article}"),
                        "img_bytes": img_bytes,
                    }
        return None

    total_thumb_bytes = 0
    for master_cat, article, gender, color in target_queries:
        row = find_match(master_cat, article, gender, color)
        if row is None:
            continue
        used_ids.add(int(row["id"]))
        img = Image.open(io.BytesIO(row["img_bytes"])).convert("RGB")
        orig_w, orig_h = img.size

        # Extract dominant garment RGB & CIELAB centroid directly from real HF product pixels
        sample_img = img.resize((48, 64), Image.Resampling.BILINEAR)
        dom_rgb, dom_lab, fg_ratio = extract_dominant_garment_rgb(sample_img.getdata())

        # Save crisp, compact JPEG thumbnail (<8 KB each) into web/thumbs/
        thumb_img = img.copy()
        thumb_img.thumbnail((160, 210), Image.Resampling.LANCZOS)
        thumb_name = f"sku_{row['id']}.jpg"
        thumb_path = THUMBS_DIR / thumb_name
        quality = 76
        buf = io.BytesIO()
        while quality >= 45:
            buf.seek(0)
            buf.truncate(0)
            thumb_img.save(buf, format="JPEG", quality=quality, optimize=True)
            if buf.tell() <= 7800:
                break
            quality -= 6
        thumb_bytes = buf.getvalue()
        thumb_path.write_bytes(thumb_bytes)
        total_thumb_bytes += len(thumb_bytes)

        selected_skus.append(
            {
                "id": row["id"],
                "gender": row["gender"],
                "masterCategory": row["masterCategory"],
                "subCategory": row["subCategory"],
                "articleType": row["articleType"],
                "baseColour": row["baseColour"],
                "season": row["season"],
                "year": row["year"],
                "usage": row["usage"],
                "productDisplayName": row["productDisplayName"],
                "thumb": f"thumbs/{thumb_name}",
                "thumb_bytes": len(thumb_bytes),
                "orig_size": [orig_w, orig_h],
                "dominant_rgb": list(dom_rgb),
                "dominant_hex": rgb_to_hex(dom_rgb),
                "dominant_lab": dom_lab.to_dict(),
                "foreground_ratio": fg_ratio,
            }
        )

    # Also compute a fast sample of 1,000 real HF images for color Lab extraction benchmark throughput
    t_px0 = time.perf_counter()
    px_count = 0
    lab_L_sum = 0.0
    fg_ratio_sum = 0.0
    first_tbl = shard_tables[0]
    imgs_col = first_tbl["image"]
    sample_n = min(1000, len(imgs_col))
    for i in range(sample_n):
        b = _extract_image_bytes(imgs_col[i].as_py())
        if not b:
            continue
        im = Image.open(io.BytesIO(b)).convert("RGB").resize((24, 32), Image.Resampling.NEAREST)
        _, lab_c, fg_r = extract_dominant_garment_rgb(im.getdata())
        lab_L_sum += lab_c.L
        fg_ratio_sum += fg_r
        px_count += 1
    t_px1 = time.perf_counter()
    t_total = time.perf_counter() - t0

    payload = {
        "dataset": {
            "repo_id": "ashraq/fashion-product-images-small",
            "parquet_shards": len(parquet_files),
            "parquet_total_mb": round(total_bytes / (1024 * 1024), 2),
            "total_skus": total_skus,
            "distinct_article_types": int(distinct_stats[0]),
            "distinct_base_colours": int(distinct_stats[1]),
            "distinct_sub_categories": int(distinct_stats[2]),
            "distinct_master_categories": int(distinct_stats[3]),
            "year_range": [int(distinct_stats[4]), int(distinct_stats[5])],
            "duckdb_rollup_ms": round((t_sql1 - t_sql0) * 1000.0, 2),
            "pixel_lab_sample_n": px_count,
            "pixel_lab_throughput_img_s": round(px_count / max(1e-6, (t_px1 - t_px0)), 1),
            "pixel_lab_mean_L": round(lab_L_sum / max(1, px_count), 2),
            "pixel_mean_fg_ratio": round(fg_ratio_sum / max(1, px_count), 3),
            "gallery_count": len(selected_skus),
            "gallery_thumbs_kb": round(total_thumb_bytes / 1024.0, 1),
            "total_pipeline_s": round(t_total, 2),
        },
        "rollups": {
            "gender": gender_dist,
            "masterCategory": master_dist,
            "subCategory": sub_dist,
            "articleType": article_dist,
            "baseColour": color_dist,
            "season": season_dist,
            "usage": usage_dist,
        },
        "gallery_skus": selected_skus,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Processed {total_skus:,} SKUs across {len(parquet_files)} Parquet shards ({payload['dataset']['parquet_total_mb']} MB)")
    print(f"DuckDB rollup time: {payload['dataset']['duckdb_rollup_ms']} ms")
    print(f"Extracted {len(selected_skus)} thumbnails ({payload['dataset']['gallery_thumbs_kb']} KB total)")
    print(f"Pixel CIELAB throughput: {payload['dataset']['pixel_lab_throughput_img_s']} img/s over {px_count} real HF images")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
