"""Tests for auto_rank module (box coordinate normalization, candidate deduplication, ranking, and union)."""
from __future__ import annotations

import numpy as np
import pytest

from server_reference.auto_rank import (
    RankedCandidates,
    box_1000_to_cxcywh_norm,
    rank_candidates,
)
from server_reference.sam3_engine import SegResult


def test_box_1000_to_cxcywh_norm():
    """Verify box coordinate conversion from 0..1000 to padded normalized cxcywh."""
    # 1. Centered box: [200, 200, 800, 800]
    # w = 0.6, h = 0.6. Pad 5% on each side = 0.03.
    # px1 = 0.17, px2 = 0.83 -> w = 0.66. cx = 0.5.
    cx, cy, pw, ph = box_1000_to_cxcywh_norm([200, 200, 800, 800], pad=0.05)
    assert cx == pytest.approx(0.5, abs=1e-5)
    assert cy == pytest.approx(0.5, abs=1e-5)
    assert pw == pytest.approx(0.66, abs=1e-5)
    assert ph == pytest.approx(0.66, abs=1e-5)

    # 2. Clamping at image boundary: [0, 0, 1000, 1000]
    cx_full, cy_full, pw_full, ph_full = box_1000_to_cxcywh_norm([0, 0, 1000, 1000], pad=0.05)
    assert cx_full == pytest.approx(0.5, abs=1e-5)
    assert cy_full == pytest.approx(0.5, abs=1e-5)
    assert pw_full == pytest.approx(1.0, abs=1e-5)
    assert ph_full == pytest.approx(1.0, abs=1e-5)

    # 3. Off-center box with clamping on left/top: [10, 10, 500, 500]
    # bx1 = 0.01, bx2 = 0.5 -> bw = 0.49. pad 5% = 0.0245.
    # px1 = max(0, 0.01 - 0.0245) = 0.0. px2 = 0.5245.
    # pw = 0.5245. cx = 0.26225.
    cx_off, cy_off, pw_off, ph_off = box_1000_to_cxcywh_norm([10, 10, 500, 500], pad=0.05)
    assert pw_off == pytest.approx(0.5245, abs=1e-4)
    assert cx_off == pytest.approx(0.26225, abs=1e-4)

    # 4. Invalid input
    with pytest.raises(ValueError):
        box_1000_to_cxcywh_norm([100, 200])  # len != 4
    with pytest.raises(ValueError):
        box_1000_to_cxcywh_norm(None)  # None


def test_rank_candidates_dedupe():
    """Verify deduplication keeps the candidate with higher SAM score and merges sources."""
    h, w = 100, 100
    # Two masks with IoU > 0.85
    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 20:80, 20:80] = True  # 60x60 = 3600

    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 21:80, 21:80] = True  # 59x59 = 3481, intersection 3481, union 3600 -> IoU ~ 0.967

    r1 = ("patch", SegResult(masks=m1, boxes_xyxy=np.array([[20, 20, 80, 80]], dtype=np.float32), scores=np.array([0.95], dtype=np.float32)))
    r2 = ("badge", SegResult(masks=m2, boxes_xyxy=np.array([[21, 21, 80, 80]], dtype=np.float32), scores=np.array([0.88], dtype=np.float32)))

    ranked = rank_candidates([r1, r2], image_size=(w, h), artwork_box_1000=None)
    assert len(ranked.rank_scores) == 1
    assert ranked.sam_scores[0] == pytest.approx(0.95)
    assert set(ranked.sources[0]) == {"patch", "badge"}


def test_rank_candidates_outside_box_dropped():
    """Candidates with inside < 0.2 are dropped when artwork_box is provided."""
    h, w = 100, 100
    box_1000 = [200, 200, 800, 800]  # pixel box: 20:80, 20:80

    # Mask entirely outside box: [0:15, 0:15]
    m_outside = np.zeros((1, h, w), dtype=bool)
    m_outside[0, 0:15, 0:15] = True

    # Mask mostly inside box: [30:70, 30:70]
    m_inside = np.zeros((1, h, w), dtype=bool)
    m_inside[0, 30:70, 30:70] = True

    r_out = ("outside", SegResult(masks=m_outside, boxes_xyxy=np.array([[0, 0, 15, 15]], dtype=np.float32), scores=np.array([0.99], dtype=np.float32)))
    r_in = ("inside", SegResult(masks=m_inside, boxes_xyxy=np.array([[30, 30, 70, 70]], dtype=np.float32), scores=np.array([0.80], dtype=np.float32)))

    ranked = rank_candidates([r_out, r_in], image_size=(w, h), artwork_box_1000=box_1000)
    assert len(ranked.rank_scores) == 1
    assert ranked.sources[0] == ["inside"]


def test_rank_candidates_inside_outranks_higher_sam_outside():
    """An inside-box candidate outranks a candidate with higher SAM score that is mostly outside."""
    h, w = 100, 100
    box_1000 = [200, 200, 800, 800]  # pixel box: [20:80, 20:80], area = 3600

    # Candidate 1: Mostly outside (inside ratio ~0.25), high SAM score 0.95
    # Let mask be 20x80 spanning [10:90, 10:30]
    # Intersection with [20:80, 20:80] is [20:80, 20:30] -> 60x10 = 600.
    # Total area = 80x20 = 1600. inside = 600/1600 = 0.375.
    # coverage = 600 / 3600 = 0.1667 >= 0.15.
    # rank = 0.95 * (0.3 + 0.7 * 0.375) = 0.95 * 0.5625 = 0.534
    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 10:90, 10:30] = True

    # Candidate 2: Completely inside (inside = 1.0), lower SAM score 0.80
    # Let mask be 30x30 in [30:60, 30:60], area = 900.
    # coverage = 900 / 3600 = 0.25 >= 0.15.
    # rank = 0.80 * (0.3 + 0.7 * 1.0) = 0.80.
    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 30:60, 30:60] = True

    r1 = ("cand1", SegResult(masks=m1, boxes_xyxy=np.array([[10, 10, 30, 90]], dtype=np.float32), scores=np.array([0.95], dtype=np.float32)))
    r2 = ("cand2", SegResult(masks=m2, boxes_xyxy=np.array([[30, 30, 60, 60]], dtype=np.float32), scores=np.array([0.80], dtype=np.float32)))

    ranked = rank_candidates([r1, r2], image_size=(w, h), artwork_box_1000=box_1000)
    assert len(ranked.rank_scores) == 2
    # cand2 ranks first despite lower SAM score
    assert ranked.sources[0] == ["cand2"]
    assert ranked.sources[1] == ["cand1"]
    assert ranked.rank_scores[0] > ranked.rank_scores[1]


def test_rank_candidates_tiny_speck_does_not_win():
    """A tiny speck inside the box does not outrank a full artwork candidate."""
    h, w = 100, 100
    box_1000 = [200, 200, 800, 800]  # pixel box area = 60x60 = 3600

    # Tiny speck: 2x2 = 4 pixels, sam_score = 0.99
    # inside = 1.0. coverage = 4 / 3600 = 0.0011. min(1, 0.0011 / 0.15) = 0.0074.
    # rank = 0.99 * 1.0 * 0.0074 = 0.0073.
    m_speck = np.zeros((1, h, w), dtype=bool)
    m_speck[0, 49:51, 49:51] = True

    # Real artwork candidate: 30x30 = 900 pixels, sam_score = 0.70
    # inside = 1.0. coverage = 900 / 3600 = 0.25 >= 0.15.
    # rank = 0.70 * 1.0 * 1.0 = 0.70.
    m_art = np.zeros((1, h, w), dtype=bool)
    m_art[0, 35:65, 35:65] = True

    r_speck = ("speck", SegResult(masks=m_speck, boxes_xyxy=np.array([[49, 49, 51, 51]], dtype=np.float32), scores=np.array([0.99], dtype=np.float32)))
    r_art = ("artwork", SegResult(masks=m_art, boxes_xyxy=np.array([[35, 35, 65, 65]], dtype=np.float32), scores=np.array([0.70], dtype=np.float32)))

    ranked = rank_candidates([r_speck, r_art], image_size=(w, h), artwork_box_1000=box_1000)
    assert ranked.sources[0] == ["artwork"]
    assert ranked.rank_scores[0] > ranked.rank_scores[1]


def test_rank_candidates_union_created_for_multipart():
    """Union candidate is created for multi-part artwork with inside >= 0.8 and ranks first."""
    h, w = 100, 100
    box_1000 = [200, 200, 800, 800]  # pixel box: 20:80, 20:80, area = 3600

    # Part 1: Top half of artwork [25:50, 30:70], area = 25x40 = 1000. inside = 1.0.
    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 25:50, 30:70] = True

    # Part 2: Bottom half of artwork [52:75, 30:70], area = 23x40 = 920. inside = 1.0.
    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 52:75, 30:70] = True

    r1 = ("top_patch", SegResult(masks=m1, boxes_xyxy=np.array([[30, 25, 70, 50]], dtype=np.float32), scores=np.array([0.90], dtype=np.float32)))
    r2 = ("bottom_patch", SegResult(masks=m2, boxes_xyxy=np.array([[30, 52, 70, 75]], dtype=np.float32), scores=np.array([0.88], dtype=np.float32)))

    ranked = rank_candidates([r1, r2], image_size=(w, h), artwork_box_1000=box_1000)

    # Union must be created and ranked first with source "[union]"
    assert ranked.sources[0] == ["[union]"]
    assert ranked.sam_scores[0] == pytest.approx(0.90)  # max of member scores
    assert ranked.rank_scores[0] > ranked.rank_scores[1]  # boosted by 1.05

    # Union bounding box recomputed from union mask
    bbox = ranked.boxes_xyxy[0]
    assert bbox[0] == 30.0  # x_min
    assert bbox[1] == 25.0  # y_min
    assert bbox[2] == 70.0  # x_max
    assert bbox[3] == 75.0  # y_max


def test_rank_candidates_union_skipped_when_equals_existing_candidate():
    """Union candidate is skipped when it equals an existing candidate that is not the best member."""
    h, w = 100, 100
    box_1000 = [200, 200, 800, 800]  # pixel box: [20:80, 20:80]

    # Part 1: Top half of artwork [25:50, 30:70], high score 0.95 (best member)
    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 25:50, 30:70] = True

    # Part 2: Bottom half of artwork [50:75, 30:70], score 0.85
    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 50:75, 30:70] = True

    # Existing candidate (e.g. from "[box]"): covering [25:75, 30:70], score 0.80 (not the best member)
    m_box = np.zeros((1, h, w), dtype=bool)
    m_box[0, 25:75, 30:70] = True

    r1 = ("top_patch", SegResult(masks=m1, boxes_xyxy=np.array([[30, 25, 70, 50]], dtype=np.float32), scores=np.array([0.95], dtype=np.float32)))
    r2 = ("bottom_patch", SegResult(masks=m2, boxes_xyxy=np.array([[30, 50, 70, 75]], dtype=np.float32), scores=np.array([0.85], dtype=np.float32)))
    r_box = ("[box]", SegResult(masks=m_box, boxes_xyxy=np.array([[30, 25, 70, 75]], dtype=np.float32), scores=np.array([0.80], dtype=np.float32)))

    ranked = rank_candidates([r1, r2, r_box], image_size=(w, h), artwork_box_1000=box_1000)

    # Union mask would be [25:75, 30:70], which has IoU 1.0 with r_box.
    # Therefore, union candidate must NOT be created.
    for s in ranked.sources:
        assert s != ["[union]"]

    # All three distinct candidates are kept
    assert len(ranked.rank_scores) == 3


def test_rank_candidates_no_union_without_box_and_sam_ordering():
    """Without artwork_box, no union is created and candidates are ordered by SAM score."""
    h, w = 100, 100

    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 20:50, 20:50] = True

    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 60:90, 60:90] = True

    r1 = ("cand1", SegResult(masks=m1, boxes_xyxy=np.array([[20, 20, 50, 50]], dtype=np.float32), scores=np.array([0.75], dtype=np.float32)))
    r2 = ("cand2", SegResult(masks=m2, boxes_xyxy=np.array([[60, 60, 90, 90]], dtype=np.float32), scores=np.array([0.92], dtype=np.float32)))

    ranked = rank_candidates([r1, r2], image_size=(w, h), artwork_box_1000=None)

    # No union candidate created
    for s in ranked.sources:
        assert s != ["[union]"]

    # Strictly sorted by SAM score desc
    assert len(ranked.rank_scores) == 2
    assert ranked.sources[0] == ["cand2"]
    assert ranked.sources[1] == ["cand1"]
    assert ranked.rank_scores[0] == pytest.approx(0.92)
    assert ranked.rank_scores[1] == pytest.approx(0.75)


def test_rank_candidates_downsampling_identity_on_small_image():
    """Ranking result on an image below 512 is identical with downsampling (where step=1 is an identity)."""
    h, w = 80, 80
    box_1000 = [200, 200, 800, 800]  # pixel box [16:64, 16:64]

    # Candidate 1: Inside box
    m1 = np.zeros((1, h, w), dtype=bool)
    m1[0, 20:40, 20:40] = True

    # Candidate 2: Inside box (non-overlapping with cand1 for union)
    m2 = np.zeros((1, h, w), dtype=bool)
    m2[0, 42:60, 20:40] = True

    # Candidate 3: Duplicate of Candidate 1 (IoU > 0.85) with lower score
    m3 = np.zeros((1, h, w), dtype=bool)
    m3[0, 20:39, 20:40] = True

    # Candidate 4: Outside box
    m4 = np.zeros((1, h, w), dtype=bool)
    m4[0, 0:10, 0:10] = True

    r1 = ("p1", SegResult(masks=m1, boxes_xyxy=np.array([[20, 20, 40, 40]], dtype=np.float32), scores=np.array([0.90], dtype=np.float32)))
    r2 = ("p2", SegResult(masks=m2, boxes_xyxy=np.array([[20, 42, 40, 60]], dtype=np.float32), scores=np.array([0.85], dtype=np.float32)))
    r3 = ("p3", SegResult(masks=m3, boxes_xyxy=np.array([[20, 20, 40, 39]], dtype=np.float32), scores=np.array([0.80], dtype=np.float32)))
    r4 = ("p4", SegResult(masks=m4, boxes_xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32), scores=np.array([0.95], dtype=np.float32)))

    results = [r1, r2, r3, r4]

    # Rank with rank_candidates (downsampling step=1 on 80x80)
    ranked = rank_candidates(results, image_size=(w, h), artwork_box_1000=box_1000)

    # Validate:
    # Candidate 4 dropped (outside)
    # Candidate 3 merged into 1 (sources = ['p1', 'p3'])
    # Union created from 1 and 2 and ranks first
    assert len(ranked.rank_scores) == 3
    assert ranked.sources[0] == ["[union]"]
    assert set(ranked.sources[1]) == {"p1", "p3"}
    assert ranked.sources[2] == ["p2"]
    assert ranked.masks.shape == (3, 80, 80)

