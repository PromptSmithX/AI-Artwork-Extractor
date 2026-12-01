"""Auto-ranking and multi-prompt candidate merging for Meta SAM 3 segmentation.

Pure numpy implementation: dedupes candidates across prompts, ranks them by overlap
with a VLM artwork bounding box, and creates union candidates for multi-part artwork.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from server_reference.sam3_engine import SegResult

__all__ = [
    "box_1000_to_cxcywh_norm",
    "RankedCandidates",
    "rank_candidates",
]


def box_1000_to_cxcywh_norm(box: list[int] | tuple[int, ...], pad: float = 0.05) -> list[float]:
    """Pad box in 0..1000 coordinates by pad (default 5%) of w/h on each side, clamp to [0,1],

    and return [cx, cy, w, h] normalized to [0, 1].
    """
    if box is None or len(box) != 4:
        raise ValueError(f"box must be a list/tuple of 4 coordinates, got {box}")

    x1, y1, x2, y2 = [float(v) for v in box]
    bx1 = x1 / 1000.0
    by1 = y1 / 1000.0
    bx2 = x2 / 1000.0
    by2 = y2 / 1000.0

    bw = bx2 - bx1
    bh = by2 - by1

    # Pad by 5% of width/height on each side, clamp to [0, 1]
    px1 = max(0.0, bx1 - pad * bw)
    py1 = max(0.0, by1 - pad * bh)
    px2 = min(1.0, bx2 + pad * bw)
    py2 = min(1.0, by2 + pad * bh)

    pw = max(0.0, px2 - px1)
    ph = max(0.0, py2 - py1)
    cx = px1 + pw / 2.0
    cy = py1 + ph / 2.0

    return [round(cx, 6), round(cy, 6), round(pw, 6), round(ph, 6)]


@dataclass
class RankedCandidates:
    """Container for multi-prompt candidates ranked by SAM and overlap scores."""

    masks: np.ndarray  # bool [N, H, W]
    boxes_xyxy: np.ndarray  # float32 [N, 4] pixel coords
    sam_scores: np.ndarray  # float32 [N]
    rank_scores: np.ndarray  # float32 [N]
    sources: list[list[str]]  # length N, source prompt strings
    inside_box_ratios: list[Optional[float]]  # length N
    fill_ratios: list[Optional[float]]  # length N


def rank_candidates(
    results: list[tuple[str, SegResult]],
    image_size: tuple[int, int] | list[int],
    artwork_box_1000: Optional[list[int] | tuple[int, ...]] = None,
    max_candidates: int = 12,
    scope: Optional[str] = None,
) -> RankedCandidates:
    """Deduplicate, rank, and optionally merge candidates from multiple prompt inferences.

    Computes IoU, inside, and coverage statistics on masks downsampled to max side 512 for speed.
    Outputs full-resolution masks.

    Args:
        results: List of (source_prompt, SegResult) pairs.
        image_size: (width, height) of the image.
        artwork_box_1000: Optional [x1, y1, x2, y2] in 0..1000 relative coordinates.
        max_candidates: Maximum number of candidates to return.
        scope: Optional scope ("entire_patch", "inner_artwork", "individual_decoration", "unknown").
    """
    w, h = int(image_size[0]), int(image_size[1])
    step = max(1, int(np.ceil(max(h, w) / 512.0)))

    # 1. Flatten all masks from all sources; drop empty masks. Precompute small mask and area once.
    raw_candidates: list[dict[str, Any]] = []
    for source_prompt, seg_res in results:
        if seg_res is None or seg_res.masks is None or len(seg_res.masks) == 0:
            continue
        n = len(seg_res.masks)
        for i in range(n):
            mask = seg_res.masks[i]
            if not mask.any():
                continue
            sam_score = float(seg_res.scores[i]) if i < len(seg_res.scores) else 0.0
            if i < len(seg_res.boxes_xyxy) and len(seg_res.boxes_xyxy[i]) == 4:
                box = np.asarray(seg_res.boxes_xyxy[i], dtype=np.float32)
            else:
                ys, xs = np.where(mask)
                box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)

            if step > 1:
                small_mask = np.ascontiguousarray(mask[::step, ::step])
            else:
                small_mask = mask
            small_area = int(np.count_nonzero(small_mask))

            raw_candidates.append({
                "mask": mask,
                "box": box,
                "sam_score": sam_score,
                "sources": [source_prompt],
                "small_mask": small_mask,
                "small_area": small_area,
            })

    # Sort descending by sam_score prior to dedupe
    raw_candidates.sort(key=lambda c: c["sam_score"], reverse=True)

    # 2. Dedupe using precomputed small masks: if mask IoU > 0.85, keep higher score, merge sources
    kept_candidates: list[dict[str, Any]] = []
    for cand in raw_candidates:
        sm = cand["small_mask"]
        sm_area = cand["small_area"]
        merged = False
        for kept in kept_candidates:
            km = kept["small_mask"]
            km_area = kept["small_area"]
            inter = int(np.count_nonzero(sm & km))
            union = sm_area + km_area - inter
            iou = inter / union if union > 0 else 0.0
            if iou > 0.85:
                # Merge sources
                for s in cand["sources"]:
                    if s not in kept["sources"]:
                        kept["sources"].append(s)
                merged = True
                break
        if not merged:
            kept_candidates.append(cand)

    for cand in kept_candidates:
        cand["is_text"] = any(s not in ("[box]", "[union]") for s in cand["sources"])

    # 3. Rank score using small masks and small box mask
    small_box_mask: Optional[np.ndarray] = None
    small_box_area: int = 0
    if artwork_box_1000 is not None and len(artwork_box_1000) == 4:
        bx1 = max(0, min(w, int(round(artwork_box_1000[0] * w / 1000.0))))
        by1 = max(0, min(h, int(round(artwork_box_1000[1] * h / 1000.0))))
        bx2 = max(0, min(w, int(round(artwork_box_1000[2] * w / 1000.0))))
        by2 = max(0, min(h, int(round(artwork_box_1000[3] * h / 1000.0))))
        if bx2 > bx1 and by2 > by1:
            box_mask = np.zeros((h, w), dtype=bool)
            box_mask[by1:by2, bx1:bx2] = True
            if step > 1:
                small_box_mask = np.ascontiguousarray(box_mask[::step, ::step])
            else:
                small_box_mask = box_mask
            small_box_area = int(np.count_nonzero(small_box_mask))

    filtered_candidates: list[dict[str, Any]] = []
    if small_box_mask is not None and small_box_area > 0:
        for cand in kept_candidates:
            sm = cand["small_mask"]
            sm_area = cand["small_area"]
            inter = int(np.count_nonzero(sm & small_box_mask))
            inside = inter / sm_area if sm_area > 0 else 0.0
            if inside < 0.2:
                # Drop candidate
                continue

            fill = inter / small_box_area
            rank = cand["sam_score"] * (0.3 + 0.7 * inside) * min(1.0, fill / 0.15)
            if fill > 0.85 and scope != "entire_patch":
                rank *= 0.5

            cand["inside"] = inside
            cand["inside_box_ratio"] = inside
            cand["fill"] = fill
            cand["box_fill_ratio"] = fill
            cand["rank_score"] = rank
            filtered_candidates.append(cand)

        # Box fallback: if at least one text candidate survived the inside filter,
        # every box_only candidate: rank *= 0.6. If there is no surviving text candidate,
        # box_only candidates keep their rank.
        has_surviving_text = any(c["is_text"] for c in filtered_candidates)
        if has_surviving_text:
            for cand in filtered_candidates:
                if not cand["is_text"]:
                    cand["rank_score"] *= 0.6
    else:
        for cand in kept_candidates:
            cand["inside"] = None
            cand["inside_box_ratio"] = None
            cand["fill"] = None
            cand["box_fill_ratio"] = None
            cand["rank_score"] = cand["sam_score"]
            filtered_candidates.append(cand)

    # 4. Union candidate (only when a box is given)
    if small_box_mask is not None and small_box_area > 0:
        potential_members = [
            c
            for c in filtered_candidates
            if c["is_text"]
            and c.get("inside") is not None
            and c["inside"] >= 0.8
            and c.get("fill") is not None
            and c["fill"] <= 0.85
        ]
        potential_members.sort(key=lambda c: c["rank_score"], reverse=True)

        union_members: list[dict[str, Any]] = []
        for cand in potential_members:
            cm = cand["small_mask"]
            cm_area = cand["small_area"]
            conflict = False
            for added in union_members:
                am = added["small_mask"]
                am_area = added["small_area"]
                inter = int(np.count_nonzero(cm & am))
                union_area = cm_area + am_area - inter
                iou = inter / union_area if union_area > 0 else 0.0
                if iou >= 0.3:
                    conflict = True
                    break
                if (cm_area > 0 and inter / cm_area >= 0.8) or (am_area > 0 and inter / am_area >= 0.8):
                    conflict = True
                    break
            if not conflict:
                union_members.append(cand)

        if len(union_members) >= 2:
            small_union_mask = np.bitwise_or.reduce([c["small_mask"] for c in union_members])
            small_union_area = int(np.count_nonzero(small_union_mask))
            union_inter = int(np.count_nonzero(small_union_mask & small_box_mask))
            union_inside = union_inter / small_union_area if small_union_area > 0 else 0.0
            union_fill = union_inter / small_box_area

            if union_fill <= 0.85:
                # Only create union if IoU is < 0.95 against EVERY kept candidate (not only the best member)
                is_redundant = False
                for cand in kept_candidates:
                    km = cand["small_mask"]
                    km_area = cand["small_area"]
                    u_inter = int(np.count_nonzero(small_union_mask & km))
                    u_union = small_union_area + km_area - u_inter
                    iou = u_inter / u_union if u_union > 0 else 0.0
                    if iou >= 0.95:
                        is_redundant = True
                        break

                if not is_redundant:
                    union_sam_score = max(c["sam_score"] for c in union_members)
                    union_rank = union_sam_score * (0.3 + 0.7 * union_inside) * min(1.0, union_fill / 0.15)
                    if union_fill > 0.85 and scope != "entire_patch":
                        union_rank *= 0.5

                    full_union_mask = np.bitwise_or.reduce([c["mask"] for c in union_members])
                    ys, xs = np.where(full_union_mask)
                    union_box = np.array(
                        [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                        dtype=np.float32,
                    )
                    filtered_candidates.append({
                        "mask": full_union_mask,
                        "box": union_box,
                        "sam_score": union_sam_score,
                        "rank_score": union_rank,
                        "sources": ["[union]"],
                        "inside": union_inside,
                        "inside_box_ratio": union_inside,
                        "fill": union_fill,
                        "box_fill_ratio": union_fill,
                        "is_text": False,
                        "small_mask": small_union_mask,
                        "small_area": small_union_area,
                    })

    # 5. Sort by rank desc, cap at max_candidates
    filtered_candidates.sort(key=lambda c: c["rank_score"], reverse=True)
    if max_candidates is not None and max_candidates > 0:
        final_candidates = filtered_candidates[:max_candidates]
    else:
        final_candidates = filtered_candidates

    n_final = len(final_candidates)
    if n_final == 0:
        return RankedCandidates(
            masks=np.zeros((0, h, w), dtype=bool),
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            sam_scores=np.zeros((0,), dtype=np.float32),
            rank_scores=np.zeros((0,), dtype=np.float32),
            sources=[],
            inside_box_ratios=[],
            fill_ratios=[],
        )

    masks = np.stack([c["mask"] for c in final_candidates], axis=0)
    boxes = np.stack([c["box"] for c in final_candidates], axis=0)
    sam_scores = np.array([c["sam_score"] for c in final_candidates], dtype=np.float32)
    rank_scores = np.array([c["rank_score"] for c in final_candidates], dtype=np.float32)
    sources = [list(c["sources"]) for c in final_candidates]
    inside_box_ratios = [c.get("inside_box_ratio") for c in final_candidates]
    fill_ratios = [c.get("box_fill_ratio") for c in final_candidates]

    return RankedCandidates(
        masks=masks,
        boxes_xyxy=boxes,
        sam_scores=sam_scores,
        rank_scores=rank_scores,
        sources=sources,
        inside_box_ratios=inside_box_ratios,
        fill_ratios=fill_ratios,
    )
