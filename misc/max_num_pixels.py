import logging
from pathlib import Path
import numpy as np
import lmdb
import blosc2
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)

# PIL's default limit is 89,478,485 pixels
PIL_PIXEL_LIMIT = 478_485


def scan_large_images(
    input_lmdb_files: list[Path],
    input_root: Path,
    pixel_threshold: int = PIL_PIXEL_LIMIT,
    max_images: int = 100,  # NEW: limit per LMDB
):
    """
    Scan LMDB files for images exceeding the pixel threshold and report their dimensions and source.
    Only scans the first `max_images` entries per LMDB for speed.
    """
    anomalies = []

    for lmdb_file in input_lmdb_files:
        logger.info(f"Scanning {lmdb_file}")

        input_env = lmdb.open(
            str(lmdb_file),
            readonly=True,
            readahead=False,
            max_dbs=2,
            lock=False,
        )
        input_db = input_env.open_db(
            key=b"image_data",
            integerkey=True,
            create=False
        )

        with input_env.begin(db=input_db, write=False) as txn:
            with txn.cursor(db=input_db) as cursor:
                for i, (key, value) in enumerate(
                    tqdm(cursor, total=max_images, desc=lmdb_file.name)
                ):
                    if i >= max_images:
                        break

                    try:
                        blosc2_array = blosc2.ndarray_from_cframe(value, copy=False)
                        image_array = np.asarray(blosc2_array)

                        if image_array.ndim == 3 and image_array.shape[0] == 1:
                            image_array = image_array.squeeze(0)

                        height, width = image_array.shape[:2]
                        total_pixels = height * width

                        if total_pixels > pixel_threshold:
                            rel_path = lmdb_file.relative_to(input_root)
                            logger.warning(
                                f"LARGE IMAGE: {rel_path} | key={int.from_bytes(key, 'little')} | "
                                f"{width}x{height} = {total_pixels:,} pixels"
                            )
                            anomalies.append({
                                "file": str(rel_path),
                                "key": int.from_bytes(key, 'little'),
                                "width": width,
                                "height": height,
                                "total_pixels": total_pixels,
                            })

                    except Exception as e:
                        logger.error(
                            f"Failed to decode key={key} in {lmdb_file.name}: {e}"
                        )

        input_env.close()

    logger.info(f"\n=== SUMMARY: {len(anomalies)} anomalously large images found ===")
    for a in anomalies:
        logger.info(
            f"  {a['file']} | key={a['key']} | "
            f"{a['width']}x{a['height']} ({a['total_pixels']:,} px)"
        )

    return anomalies


def main():
    input_root = Path(
        "/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/IFCB"
    )

    lmdb_files = list(input_root.rglob("*.lmdb"))
    logger.info(f"Found {len(lmdb_files)} LMDB files")

    # invert lmdb list
    lmdb_files = sorted(lmdb_files, key=lambda p: str(p), reverse=True)

    scan_large_images(
        input_lmdb_files=lmdb_files,
        input_root=input_root,
        pixel_threshold=PIL_PIXEL_LIMIT,
        max_images=100,  # control here if needed
    )


if __name__ == "__main__":
    main()