import base64
import io
from fractions import Fraction

import numpy as np
from PIL import Image

CLOSEUP_SIDE = 1024
VIEW_MIN, VIEW_MAX = 512, 768
SHEET_TILE = 384
DETAIL_LOSS = 3  # percent of a view's mean fine detail
DETAIL_VIEWS = 2  # views that must each lose more than DETAIL_LOSS
MAP_OVERLAP = 85  # percent object-mask IoU below which the two versions do not line up and the change map is left out


def png_data_url(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def data_url(image: bytes) -> str:
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")


def to_jpeg(image: Image.Image | bytes) -> bytes:
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90, subsampling=0)
    return buffer.getvalue()


def zoomed_views(grid: bytes, columns: int = 2, rows: int = 2) -> list[bytes]:
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top:top + height, left:left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                         if ys.size else None)
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    side = min(min(width, height), int(max(sides, default=min(width, height)) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    views = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = image.crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def view_sheet(views: list[bytes]) -> bytes:
    gap = 6
    sheet = Image.new("RGB", (2 * SHEET_TILE + gap, 2 * SHEET_TILE + gap), (200, 200, 200))
    for index, view in enumerate(views):
        row, column = divmod(index, 2)
        tile = Image.open(io.BytesIO(view)).convert("RGB").resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS)
        sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    return to_jpeg(sheet)


def object_closeup(image: bytes) -> bytes | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 0.08 * max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))
    left, right = max(0.0, xs[0] - pad) / 256, min(256.0, xs[-1] + 1 + pad) / 256
    top, bottom = max(0.0, ys[0] - pad) / 256, min(256.0, ys[-1] + 1 + pad) / 256
    if (right - left) * (bottom - top) > 0.6:
        return None
    crop = photo.crop((int(left * photo.width), int(top * photo.height),
                       int(right * photo.width), int(bottom * photo.height)))
    scale = CLOSEUP_SIDE / max(crop.size)
    return to_jpeg(crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS))


def _detail_planes(shot: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A judge close-up at half resolution, in integers: luma (2126 R + 7152 G + 722 B, summed over each 2x2 block), the
    object mask (all four pixels of the block have a channel below 250), that mask eroded by 2 px, and |4-neighbour
    Laplacian of luma| inside the eroded mask (zero elsewhere), so the silhouette edge does not count as detail."""
    rgb = np.asarray(Image.open(io.BytesIO(shot)).convert("RGB"), dtype=np.int64)
    rgb = rgb[: rgb.shape[0] // 2 * 2, : rgb.shape[1] // 2 * 2]
    luma = rgb[..., 0] * 2126 + rgb[..., 1] * 7152 + rgb[..., 2] * 722
    luma = luma[0::2, 0::2] + luma[0::2, 1::2] + luma[1::2, 0::2] + luma[1::2, 1::2]
    full = (rgb < 250).any(axis=2)
    mask = full[0::2, 0::2] & full[0::2, 1::2] & full[1::2, 0::2] & full[1::2, 1::2]
    inner = mask
    for _ in range(2):
        eroded = np.zeros_like(inner)
        eroded[1:-1, 1:-1] = inner[1:-1, 1:-1]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded[1:-1, 1:-1] &= inner[1 + dy:inner.shape[0] - 1 + dy, 1 + dx:inner.shape[1] - 1 + dx]
        inner = eroded
    lap = np.zeros_like(luma)
    lap[1:-1, 1:-1] = np.abs(4 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:])
    return luma, mask, inner, np.where(inner, lap, 0)


def _box9(values: np.ndarray) -> np.ndarray:
    """Sum over the 9x9 window around each pixel (zeros outside the image), exact in int64."""
    total = np.zeros((values.shape[0] + 9, values.shape[1] + 9), dtype=np.int64)
    total[1:, 1:] = np.pad(values, 4).cumsum(axis=0).cumsum(axis=1)
    return total[9:, 9:] - total[:-9, 9:] - total[9:, :-9] + total[:-9, :-9]


def _square(mask: np.ndarray, scale: int) -> tuple[int, int, int]:
    """Left, top and side of a square around the object in `mask`, in the pixels of the image `scale` times larger."""
    limit = scale * min(mask.shape)
    ys, xs = np.flatnonzero(mask.any(axis=1)) * scale, np.flatnonzero(mask.any(axis=0)) * scale
    if not ys.size:
        return 0, 0, limit
    side = min(limit, max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0])) * 112 // 100 + 2 * scale)
    left = min(max((int(xs[0]) + int(xs[-1]) + scale - side) // 2, 0), limit - side)
    top = min(max((int(ys[0]) + int(ys[-1]) + scale - side) // 2, 0), limit - side)
    return left, top, side


def _change_map(new: tuple[np.ndarray, ...], old_lap: np.ndarray, old_sum: int, old_count: int) -> Image.Image:
    """The newer version in light grey on white; blue where its 9x9 local fine detail fell, red where it rose, by more than
    half of the older version's mean detail in that view."""
    luma, mask, _, lap = new
    grey = np.where(mask, 150 + (luma // 40000) * 105 // 255, 255).astype(np.uint8)
    rgb = np.repeat(grey[..., None], 3, axis=2)
    change = (_box9(old_lap) - _box9(lap)) * (2 * old_count)
    rgb[change > 81 * old_sum] = (40, 90, 255)
    rgb[change < -81 * old_sum] = (230, 50, 40)
    return Image.fromarray(rgb, "RGB")


def detail_sheet(before: list[bytes], after: list[bytes]) -> tuple[bytes, list[tuple[int, int]], bool] | None:
    """Fine detail lost from one version of a module to the next, measured on their judge close-ups (same cameras).
    A view loses when the mean |Laplacian| inside its eroded object mask falls by more than DETAIL_LOSS percent. When at
    least DETAIL_VIEWS views lose: the sheet with one row for each of the two largest losses (before | after | change map;
    no map column when a row's object masks overlap less than MAP_OVERLAP percent, so the pixels do not line up), the
    rows as (view index, percent lost), and whether the map is shown. Otherwise None."""
    planes = [(_detail_planes(old), _detail_planes(new)) for old, new in zip(before, after, strict=True)]
    totals = [(int(old[3].sum()), int(old[2].sum()), int(new[3].sum()), int(new[2].sum())) for old, new in planes]
    lost = sorted((Fraction(new_sum * old_count, old_sum * new_count), view)
                  for view, (old_sum, old_count, new_sum, new_count) in enumerate(totals)
                  if old_sum and new_count and 100 * new_sum * old_count < (100 - DETAIL_LOSS) * old_sum * new_count)
    if len(lost) < DETAIL_VIEWS:
        return None
    rows = [view for _, view in lost[:2]]
    mapped = all(100 * int((planes[v][0][1] & planes[v][1][1]).sum()) >= MAP_OVERLAP * int((planes[v][0][1] | planes[v][1][1]).sum())
                 for v in rows)
    columns, gap = 3 if mapped else 2, 6
    sheet = Image.new("RGB", (columns * SHEET_TILE + (columns - 1) * gap, len(rows) * SHEET_TILE + (len(rows) - 1) * gap),
                      (200, 200, 200))
    for row, view in enumerate(rows):
        old, new = planes[view]
        left, top, side = _square(old[1] | new[1], 2)
        tiles = [Image.open(io.BytesIO(shot[view])).convert("RGB").crop((left, top, left + side, top + side))
                 .resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS) for shot in (before, after)]
        if mapped:
            old_sum, old_count = totals[view][:2]
            tiles.append(_change_map(new, old[3], old_sum, old_count).crop((left // 2, top // 2, (left + side) // 2, (top + side) // 2))
                         .resize((SHEET_TILE, SHEET_TILE), Image.Resampling.BILINEAR))
        for column, tile in enumerate(tiles):
            sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    percents = [100 - 100 * totals[v][2] * totals[v][1] // (totals[v][0] * totals[v][3]) for v in rows]
    return to_jpeg(sheet), list(zip(rows, percents, strict=True)), mapped
