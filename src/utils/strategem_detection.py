import time
import csv
import json
import os
from collections import namedtuple

import cv2
import numpy as np

from src.utils.cannyEdgeImplement import apply_scharr_operator
from src.utils.screen_regions import get_hud_region, scale_pixels

# weights สำหรับการคำนวณ Hybrid Score (ปรับได้ตามความเหมาะสม) sum ต้องเท่ากับ 1.0
HYBRID_EDGE_WEIGHT = 0.40
HYBRID_GRAY_WEIGHT = 0.40
HYBRID_HASH_WEIGHT = 0.20

MATCH_THRESHOLD = 0.5 #this will be overridden by main.py for more strict matching
HYBRID_MATCH_MARGIN = 0.005 #this will be overridden by main.py for more strict matching
PHASH_BITS = 256
MAX_DIAGNOSTIC_CANDIDATES = 15
HOG_SIZE = 64
HOG_MATCH_THRESHOLD = 0.70
HOG_DESCRIPTOR = cv2.HOGDescriptor(
    (HOG_SIZE, HOG_SIZE),
    (24, 24),
    (8, 8),
    (8, 8),
    9,
)
MIN_ICON_SIZE = 30
MAX_ICON_SIZE = 100
MIN_ICON_AREA = 1800
ICON_PADDING = 1
DEFAULT_STRATEGEM_NAMES = {
    "resupply",
    "reinforce",
    "sos beacon",
    "eagle rearm",
}
KNOWN_DUPLICATE_TEMPLATE_PAIRS = (("1434342", "242424"),)
LOW_CONFIDENCE_TEMPLATE_LIMITS = {"242424": 0.60}

DetectionAssets = namedtuple(
    "DetectionAssets",
    ["strategems_by_code", "templates", "template_features"],
)


def is_default_strategem(strategem):
    return strategem.get("name", "").casefold() in DEFAULT_STRATEGEM_NAMES


def filter_known_duplicate_templates(templates, score_metadata=None):
    filtered = dict(templates)
    for canonical_code, duplicate_code in KNOWN_DUPLICATE_TEMPLATE_PAIRS:
        canonical = filtered.get(canonical_code)
        duplicate = filtered.get(duplicate_code)
        if canonical is not None and duplicate is not None and np.array_equal(canonical, duplicate):
            filtered.pop(duplicate_code)

    score_metadata = score_metadata or {}
    for code, minimum_score in LOW_CONFIDENCE_TEMPLATE_LIMITS.items():
        metadata = score_metadata.get(code)
        score = metadata.get("score") if isinstance(metadata, dict) else metadata
        try:
            score = float(score)
        except (TypeError, ValueError):
            continue
        if score < minimum_score:
            filtered.pop(code, None)
    return filtered


def load_detection_assets(csv_file="./src/strategems.csv", img_dir="./img"):
    strategems_by_code = {}
    templates = {}

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["Code"]
            display_name = (row.get("Name") or row.get("OriginalName") or "").strip()
            original_name = (row.get("OriginalName") or display_name).strip()
            strategems_by_code[code] = {
                "index": row["Index"],
                "name": display_name,
                "original_name": original_name,
                "code": code,
                "key": code,
            }

            img_path = os.path.join(img_dir, f"{code}.png")
            if os.path.exists(img_path):
                template_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if template_img is not None:
                    templates[code] = template_img

    score_file = os.path.join(img_dir, "_scores.json")
    try:
        with open(score_file, "r", encoding="utf-8") as file_obj:
            score_metadata = json.load(file_obj)
    except (OSError, ValueError):
        score_metadata = {}

    templates = filter_known_duplicate_templates(templates, score_metadata)
    return DetectionAssets(
        strategems_by_code=strategems_by_code,
        templates=templates,
        template_features=build_template_features(templates),
    )


def ensure_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize_lightness(img):
    # หากภาพเป็นขาวดำอยู่แล้ว (2D array) ให้คืนค่าเดิมกลับไป
    if img.ndim == 2:
        lightness = img
    else:
        # 1. ดึงความสว่าง (Lightness) จาก LAB color space 
        # (ใช้เพื่อดูรายละเอียดสีขาวด้านใน เช่น ลูกกระสุน)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        # 2. ดึงความอิ่มตัวสี (Saturation) จาก HSV color space
        # (ใช้เพื่อดึงกรอบสี แดง/เขียว/ฟ้า ให้หลุดออกมาจากท้องฟ้า/เมฆสีขาว)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s_channel = hsv[:, :, 1]

        # 3. นำทั้งสองส่วนมารวมกัน (Blend)
        # ให้ความสำคัญกับความสว่าง (70%) และกรอบสี (30%)
        # ทำให้ขอบกรอบแข็งแรงขึ้นในขณะที่รายละเอียดสัญลักษณ์ด้านในไม่หายไป
        blended = cv2.addWeighted(l_channel, 0.7, s_channel, 0.3, 0)
        lightness = blended

    # นำไปปรับ Contrast และลด Noise ตามปกติ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = clahe.apply(lightness)
    return cv2.bilateralFilter(balanced, d=7, sigmaColor=60, sigmaSpace=60)


def auto_canny(img, sigma=0.20): 
    median = float(np.median(img))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    if upper <= lower:
        lower, upper = 30, 90
    return cv2.Canny(img, lower, upper)


def close_edges(edges):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def preprocess_contours_old(img):
    gray = ensure_gray(img)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(gray, 50, 150)


def preprocess_contours_new(img):
    scale_factor = 2.0
    high_res = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(high_res, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(high_res, cv2.COLOR_BGR2HSV)

    l_channel = lab[:, :, 0]
    s_channel = hsv[:, :, 1]

    blended = cv2.addWeighted(l_channel, 0.50, s_channel, 0.50, 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = clahe.apply(blended)

    smoothed = cv2.bilateralFilter(balanced, d=7, sigmaColor=50, sigmaSpace=50)

    median = float(np.median(smoothed))
    sigma = 0.20
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    if upper <= lower:
        lower, upper = 20, 80

    edges = cv2.Canny(smoothed, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    closed_edges = cv2.dilate(closed_edges, kernel, iterations=1)

    final_edges = cv2.resize(
        closed_edges,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )
    return final_edges


def old_edge_features(img):
    gray = ensure_gray(img)
    sobel = ensure_uint8(apply_scharr_operator(gray))
    canny = cv2.Canny(gray, 50, 150)
    return cv2.bitwise_or(sobel, canny)


def new_edge_features(img):
    # 1. ปรับแสง UI ก่อน เพื่อไม่ให้ความมืดของฉากหลังมารบกวน
    normalized = normalize_lightness(img)
    
    # 2. ส่งภาพที่ปรับแสงแล้ว ไปทำ Edge Detection สไตล์ PineTools
    return pinetools_laplacian_edge(normalized)

def pinetools_laplacian_edge(img):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    laplacian_kernel = np.array([
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, 24, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1]
    ], dtype=np.float32)
    
    lap_result = cv2.filter2D(gray, cv2.CV_64F, laplacian_kernel)
    abs_lap = np.absolute(lap_result)
    clipped_lap = np.clip(abs_lap, 0, 255).astype(np.uint8)
    
    # กลับสีเป็นพื้นขาว เส้นขอบดำ
    return cv2.bitwise_not(clipped_lap)

def ensure_uint8(img):
    if img.dtype == np.uint8:
        return img
    return np.uint8(np.clip(img, 0, 255))


# เปลี่ยน hash_size จาก 8 เป็น 16
def image_phash(img, hash_size=16, highfreq_factor=4): 
    gray = normalize_lightness(img)
    size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:hash_size, :hash_size]
    median = np.median(low_freq[1:, 1:])

    value = 0
    for bit in low_freq.flatten() > median:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(left, right):
    return int(left ^ right).bit_count()


def hog_descriptor(img):
    gray = ensure_gray(img)
    resized = cv2.resize(gray, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)
    descriptor = HOG_DESCRIPTOR.compute(resized).reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(descriptor))
    return descriptor / norm if norm else descriptor


def build_template_features(templates):
    features = {}
    for code, template in templates.items():
        normalized = normalize_lightness(template)
        features[code] = {
            "gray": template,
            "normalized": normalized,
            "edges": new_edge_features(template),
            "hash": image_phash(template),
            "hog": hog_descriptor(template),
        }
    return features


def detect_icon_boxes_old(hud_img):
    return _detect_icon_boxes(
        hud_img=hud_img,
        edges=preprocess_contours_old(hud_img),
        min_icon_size=MIN_ICON_SIZE,
        max_icon_size=MAX_ICON_SIZE,
        min_icon_area=MIN_ICON_AREA,
        icon_padding=ICON_PADDING,
        retrieval_mode=cv2.RETR_EXTERNAL,
        max_x_ratio=0.3,
    )


def detect_icon_boxes_new(hud_img, scale=1.0):
    return _detect_icon_boxes(
        hud_img=hud_img,
        edges=preprocess_contours_new(hud_img),
        min_icon_size=scale_pixels(MIN_ICON_SIZE, scale, minimum=12),
        max_icon_size=scale_pixels(MAX_ICON_SIZE, scale, minimum=13),
        min_icon_area=max(250, int(round(MIN_ICON_AREA * scale * scale))),
        icon_padding=scale_pixels(ICON_PADDING, scale, minimum=1),
        retrieval_mode=cv2.RETR_LIST,
        max_x_ratio=0.16,
    )


def _detect_icon_boxes(
    hud_img,
    edges,
    min_icon_size,
    max_icon_size,
    min_icon_area,
    icon_padding,
    retrieval_mode,
    max_x_ratio,
):
    # 🌟 1. หา Contour (ดึงลำดับชั้นด้วย RETR_TREE เผื่อซ่อนในพุ่มไม้)
    cnts, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    max_icon_x = hud_img.shape[1] * max_x_ratio

    if hierarchy is not None:
        for c, h in zip(cnts, hierarchy[0]):
            x, y, w, box_h = cv2.boundingRect(c)
            aspect = w / float(box_h) if box_h != 0 else 0
            area = w * box_h

            if x >= max_icon_x:
                continue

            child_idx = h[2]  
            parent_idx = h[3] 

            is_valid_size = (0.7 < aspect < 1.3) and (min_icon_area < area) and (min_icon_size <= w <= max_icon_size)
            
            if is_valid_size:
                candidates.append((x, y, w, box_h, area))
            elif child_idx != -1: 
                pass 

    expected_area = ((min_icon_size + max_icon_size) / 2.0) ** 2

    # 🌟 2. ลบกล่องซ้อนทับ (Smart NMS)
    boxes = []
    for x, y, w, box_h, _area in remove_overlapping_boxes(candidates, expected_area):
        y_start = max(0, y - icon_padding)
        x_start = max(0, x - icon_padding)
        
        boxes.append({
            "y": y_start,
            "x": x_start,
            "w": w + (icon_padding * 2),
            "h": box_h + (icon_padding * 2)
        })

    # ==========================================
    # 🌟 3. กรองด้วย 3 กฎเหล็ก
    # ==========================================
    if len(boxes) >= 2:
        # --- Rule 1: Similar Size Rule ---
        median_w = np.median([b["w"] for b in boxes])
        median_h = np.median([b["h"] for b in boxes])
        size_tolerance = 0.30  
        
        size_filtered = []
        for b in boxes:
            w_diff = abs(b["w"] - median_w) / median_w
            h_diff = abs(b["h"] - median_h) / median_h
            if w_diff <= size_tolerance and h_diff <= size_tolerance:
                size_filtered.append(b)
        boxes = size_filtered

    if len(boxes) >= 2:
        # --- Rule 2: Alignment Rule ---
        median_left = np.median([b["x"] for b in boxes])
        median_right = np.median([b["x"] + b["w"] for b in boxes])
        alignment_tolerance = 12

        aligned_boxes = []
        for b in boxes:
            is_left_aligned = abs(b["x"] - median_left) <= alignment_tolerance
            is_right_aligned = abs((b["x"] + b["w"]) - median_right) <= alignment_tolerance
            if is_left_aligned or is_right_aligned:
                aligned_boxes.append(b)
        boxes = aligned_boxes

    if len(boxes) >= 2:
        # --- Rule 3: Vertical Gap & Cluster Rule ---
        boxes = sorted(boxes, key=lambda b: b["y"])
        median_h = np.median([b["h"] for b in boxes])
        max_gap = median_h * 2.5 
        
        clusters = []
        current_cluster = [boxes[0]]
        for i in range(1, len(boxes)):
            dist = boxes[i]["y"] - boxes[i-1]["y"]
            if dist <= max_gap:
                current_cluster.append(boxes[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [boxes[i]]
        clusters.append(current_cluster)
        boxes = max(clusters, key=len)

    # ==========================================
    # 🌟 4. Smart Top-Left Normalization (อุดช่องโหว่กรณี "ทุกช่องมีเลขห้อยท้ายหมด")
    # ==========================================
    if len(boxes) > 0:
        boxes = sorted(boxes, key=lambda b: b["y"])
        
        all_w = [b["w"] for b in boxes]
        all_h = [b["h"] for b in boxes]
        
        # 1. หาความกว้างที่เล็กที่สุด (ถ้ามีสักช่องที่ไม่มีเลขห้อยท้าย นี่คือขนาดแท้จริง!)
        min_w = min(all_w)
        
        # 2. คำนวณระยะห่างระหว่างช่อง (Grid Step) เพื่อสร้างไม้บรรทัด
        gaps = [boxes[i]["y"] - boxes[i-1]["y"] for i in range(1, len(boxes))]
        valid_gaps = [g for g in gaps if g < np.median(all_h) * 1.5]
        
        if valid_gaps:
            robust_step = np.median(valid_gaps)
            # 3. เช็คจับผิด: ถ้าระยะความกว้างที่เล็กที่สุด ดันใหญ่จนเกือบชนช่องถัดไป (ratio > 0.95)
            # นั่นแปลว่า "พกของที่มีเลขห้อยท้ายมาทั้ง 4 ช่องเลยนี่นา!"
            if (min_w / robust_step) > 0.95:
                # โดนจับได้แล้ว! บังคับลดขนาดกลับไปเป็น 88% ของระยะช่อง (ขนาดมาตรฐานเกม)
                square_size = int(robust_step * 0.88)
            else:
                # ถ้ารอดแปลว่ามีช่องปกติอยู่ ใช้ขนาดของช่องปกตินั้นได้เลย
                square_size = min_w
        else:
            square_size = min_w

        for b in boxes:
            # ยึดมุมซ้ายบนเป็นสมอเรือ แล้วบังคับสวมขนาดที่ถูกต้องทับลงไป
            b["w"] = square_size
            b["h"] = square_size
            
        print(f"\n--- DEBUG: Smart Top-Left Normalization Active ---")
        print(f"    Forced Square Size: {square_size}x{square_size}")

    # ==========================================

    final_result = []
    for b in boxes:
        icon_region = hud_img[b["y"]:b["y"]+b["h"], b["x"]:b["x"]+b["w"]]
        if icon_region.size > 0:
            final_result.append((b["y"], b["x"], b["w"], b["h"], ensure_gray(icon_region)))

    return sorted(final_result, key=lambda i: i[0])


def remove_overlapping_boxes(candidates, expected_area, overlap_threshold=0.45):
    selected = []
    for candidate in sorted(candidates, key=lambda item: abs(item[4] - expected_area)):
        if any(overlap_ratio(candidate, existing) > overlap_threshold for existing in selected):
            continue
        selected.append(candidate)
    return selected


def overlap_ratio(left_box, right_box):
    lx, ly, lw, lh, _left_area = left_box
    rx, ry, rw, rh, _right_area = right_box

    inter_left = max(lx, rx)
    inter_top = max(ly, ry)
    inter_right = min(lx + lw, rx + rw)
    inter_bottom = min(ly + lh, ry + rh)

    inter_w = max(0, inter_right - inter_left)
    inter_h = max(0, inter_bottom - inter_top)
    inter_area = inter_w * inter_h
    smaller_area = min(lw * lh, rw * rh)

    if smaller_area == 0:
        return 0.0
    return inter_area / smaller_area


def match_edges(search_edges, template_edges, scales):
    best_val = -1.0
    best_loc = None
    best_scale = None
    best_size = None

    for scale in scales:
        resized = cv2.resize(
            template_edges,
            None,
            fx=float(scale),
            fy=float(scale),
            interpolation=cv2.INTER_LINEAR,
        )

        h, w = resized.shape
        if h > search_edges.shape[0] or w > search_edges.shape[1]:
            continue

        result = cv2.matchTemplate(search_edges, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if not np.isfinite(max_val):
            continue

        if max_val > best_val:
            best_val = float(max_val)
            best_loc = max_loc
            best_scale = float(scale)
            best_size = (w, h)

            if best_val > 0.85:
                break

    return {
        "location": best_loc,
        "scale": best_scale,
        "score": best_val,
        "size": best_size,
    }


def fit_template_scales(search_img, template_img):
    ih, iw = template_img.shape[:2]
    fit_scale = min(search_img.shape[0] / ih, search_img.shape[1] / iw)
    min_scale = max(0.25, fit_scale * 0.65)
    max_scale = min(2.5, max(fit_scale * 1.35, min_scale + 0.05))
    return np.linspace(min_scale, max_scale, 14)


def old_template_match(icon_region, template):
    search_edges = old_edge_features(icon_region)
    template_edges = old_edge_features(template)
    scales = np.linspace(0.7, 1.8, 12)
    return match_edges(search_edges, template_edges, scales)


def new_template_match(icon_region, template_feature):
    search_edges = new_edge_features(icon_region)
    template_edges = template_feature["edges"]
    scales = fit_template_scales(search_edges, template_edges)
    return match_edges(search_edges, template_edges, scales)


def build_query_features(icon_region):
    normalized = normalize_lightness(icon_region)
    return {
        "normalized": normalized,
        "edges": new_edge_features(icon_region),
        "hash": image_phash(icon_region),
    }


def hash_similarity(query_hash, template_hash):
    distance = hamming_distance(query_hash, template_hash)
    return max(0.0, 1.0 - (distance / float(PHASH_BITS)))


def clamp_match_score(score):
    return max(0.0, float(score)) if np.isfinite(score) else 0.0


def hybrid_template_match(
    query_features,
    template_feature,
    edge_weight=HYBRID_EDGE_WEIGHT,
    gray_weight=HYBRID_GRAY_WEIGHT,
    hash_weight=HYBRID_HASH_WEIGHT,
):
    scales = fit_template_scales(query_features["edges"], template_feature["edges"])
    edge_result = match_edges(query_features["edges"], template_feature["edges"], scales)
    gray_result = match_edges(
        query_features["normalized"],
        template_feature["normalized"],
        scales,
    )
    edge_score = clamp_match_score(edge_result["score"])
    gray_score = clamp_match_score(gray_result["score"])
    phash_score = hash_similarity(query_features["hash"], template_feature["hash"])
    score = (
        (edge_score * edge_weight)
        + (gray_score * gray_weight)
        + (phash_score * hash_weight)
    )

    return {
        "location": edge_result["location"],
        "scale": edge_result["scale"],
        "score": score,
        "size": edge_result["size"],
        "edge_score": edge_score,
        "gray_score": gray_score,
        "hash_score": phash_score,
    }


def shortlist_by_query_hash(query_hash, template_features, available_codes, limit=15):
    if limit is None or limit <= 0 or limit >= len(available_codes):
        return list(available_codes)

    ranked = sorted(
        available_codes,
        key=lambda code: hamming_distance(query_hash, template_features[code]["hash"]),
    )
    return ranked[:limit]


def shortlist_by_hash(icon_region, template_features, available_codes, limit=15):
    return shortlist_by_query_hash(
        image_phash(icon_region),
        template_features,
        available_codes,
        limit,
    )


def detect_strategems_old(
    screenshot,
    assets,
    match_threshold=MATCH_THRESHOLD,
    include_defaults=False,
    max_results=4,
    skip_first=2,
    verbose=False,
    return_diagnostics=False,
    debug_dir="./output/debug",
):
    hud_img = screenshot[30:800, 30:600]
    icon_boxes = detect_icon_boxes_old(hud_img)
    return _match_detected_boxes(
        icon_boxes=icon_boxes[skip_first:] if len(icon_boxes) > skip_first else [],
        assets=assets,
        match_threshold=match_threshold,
        include_defaults=include_defaults,
        max_results=max_results,
        mode="old",
        verbose=verbose,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
        coordinate_offset=(30, 30),
        slot_offset=skip_first,
    )


def detect_strategems_new(
    screenshot,
    assets,
    match_threshold=MATCH_THRESHOLD,
    include_defaults=False,
    max_results=4,
    skip_first=2,
    phash_candidates=15,
    verbose=False,
    return_diagnostics=False,
    debug_dir="./output/debug",
):
    hud_img, hud_region = get_hud_region(screenshot)
    icon_boxes = detect_icon_boxes_new(hud_img, hud_region.scale)
    return _match_detected_boxes(
        icon_boxes=icon_boxes[skip_first:] if len(icon_boxes) > skip_first else [],
        assets=assets,
        match_threshold=match_threshold,
        include_defaults=include_defaults,
        max_results=max_results,
        mode="new",
        phash_candidates=phash_candidates,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
        coordinate_offset=(hud_region.left, hud_region.top),
        slot_offset=skip_first,
    )


def detect_strategems_hybrid(
    screenshot,
    assets,
    match_threshold=MATCH_THRESHOLD,
    include_defaults=False,
    max_results=4,
    skip_first=2,
    phash_candidates=15,
    hybrid_margin=HYBRID_MATCH_MARGIN,
    verbose=False,
    hybrid_weights=None,
    return_diagnostics=False,
    debug_dir="./output/debug",
):
    hud_img, hud_region = get_hud_region(screenshot)
    icon_boxes = detect_icon_boxes_new(hud_img, hud_region.scale)
    return _match_detected_boxes(
        icon_boxes=icon_boxes[skip_first:] if len(icon_boxes) > skip_first else [],
        assets=assets,
        match_threshold=match_threshold,
        include_defaults=include_defaults,
        max_results=max_results,
        mode="hybrid",
        phash_candidates=phash_candidates,
        hybrid_margin=hybrid_margin,
        verbose=verbose,
        hybrid_weights=hybrid_weights,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
        coordinate_offset=(hud_region.left, hud_region.top),
        slot_offset=skip_first,
    )


def detect_strategems_hog(
    screenshot,
    assets,
    match_threshold=HOG_MATCH_THRESHOLD,
    include_defaults=False,
    max_results=4,
    skip_first=2,
    verbose=False,
    return_diagnostics=False,
    debug_dir="./output/debug",
):
    """Match all detected slots with HOG features and global one-to-one assignment."""
    hud_img, hud_region = get_hud_region(screenshot)
    icon_boxes = detect_icon_boxes_new(hud_img, hud_region.scale)
    visible_boxes = icon_boxes[skip_first:] if len(icon_boxes) > skip_first else []
    return _match_detected_boxes_hog(
        icon_boxes=visible_boxes,
        assets=assets,
        match_threshold=match_threshold,
        include_defaults=include_defaults,
        max_results=max_results,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
        coordinate_offset=(hud_region.left, hud_region.top),
        slot_offset=skip_first,
    )


def _global_hog_assignment(slot_candidates, match_threshold):
    pairs = [
        (candidate["score"], slot_index, candidate["code"])
        for slot_index, candidates in enumerate(slot_candidates)
        for candidate in candidates
        if candidate["score"] >= match_threshold
    ]
    selected = {}
    used_codes = set()
    for score, slot_index, code in sorted(pairs, key=lambda item: (-item[0], item[1], item[2])):
        if slot_index in selected or code in used_codes:
            continue
        selected[slot_index] = {"score": score, "code": code}
        used_codes.add(code)
    return selected


def _match_detected_boxes_hog(
    icon_boxes,
    assets,
    match_threshold,
    include_defaults,
    max_results,
    verbose=False,
    return_diagnostics=False,
    debug_dir=None,
    coordinate_offset=(0, 0),
    slot_offset=0,
):
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    codes = [
        code for code in assets.templates
        if code in assets.strategems_by_code
    ]
    slot_candidates = []
    for _y, _x, _width, _height, icon_region in icon_boxes:
        query = hog_descriptor(icon_region)
        candidates = []
        for code in codes:
            template_hog = assets.template_features[code].get("hog")
            if template_hog is None:
                template_hog = hog_descriptor(assets.templates[code])
            score = float(np.dot(query, template_hog))
            candidates.append({
                "code": code,
                "name": assets.strategems_by_code[code]["name"],
                "score": score,
                "hog_score": score,
            })
        candidates.sort(key=lambda item: (-item["score"], item["code"]))
        slot_candidates.append(candidates)

    assignments = _global_hog_assignment(slot_candidates, match_threshold)
    detected = []
    diagnostics = []
    claimed_before_slot = set()

    for index, (box, candidates) in enumerate(zip(icon_boxes, slot_candidates), start=1):
        y, x, width, height, icon_region = box
        slot = index + slot_offset
        selected = assignments.get(index - 1)
        best_candidate = candidates[0] if candidates else None
        second_score = candidates[1]["score"] if len(candidates) > 1 else None
        margin = (
            best_candidate["score"] - second_score
            if best_candidate and second_score is not None else None
        )
        diagnostic_candidates = candidates[:MAX_DIAGNOSTIC_CANDIDATES] if return_diagnostics else []

        if debug_dir:
            for existing_file in os.listdir(debug_dir):
                if existing_file.startswith(f"slot_{index}_"):
                    try:
                        os.remove(os.path.join(debug_dir, existing_file))
                    except OSError:
                        pass

        entry = assets.strategems_by_code[selected["code"]] if selected else None
        score = float(
            selected["score"]
            if selected
            else best_candidate["score"] if best_candidate else 0.0
        )
        reason = "matched"
        accepted = bool(entry)
        if not selected:
            reason = (
                "below_threshold"
                if not best_candidate or best_candidate["score"] < match_threshold
                else "global_assignment_conflict"
            )
        elif not include_defaults and is_default_strategem(entry):
            reason = "default_filtered"
            accepted = False
        elif entry:
            result = entry.copy()
            result["confidence"] = score
            result["detector"] = "hog"
            result["match_scale"] = None
            result["hog_score"] = score
            result["match_margin"] = margin
            detected.append(result)

        if debug_dir:
            status = "match" if selected and reason != "default_filtered" else reason
            code_suffix = f"_{entry['code']}" if entry else ""
            cv2.imwrite(os.path.join(debug_dir, f"slot_{index}_{status}{code_suffix}.png"), icon_region)

        if verbose:
            if selected and reason == "matched":
                print(f"[hog] icon {slot}: matched {entry['name']} ({score:.3f})")
            elif selected and reason == "default_filtered":
                print(f"[hog] icon {slot}: skipped default {entry['name']} ({score:.3f})")
            else:
                print(f"[hog] icon {slot}: no match ({reason}; best {score:.3f})")

        if return_diagnostics:
            diagnostics.append({
                "slot": slot,
                "box": {
                    "x": int(x + coordinate_offset[0]),
                    "y": int(y + coordinate_offset[1]),
                    "width": int(width),
                    "height": int(height),
                },
                "predicted_code": entry["code"] if entry else None,
                "predicted_name": entry["name"] if entry else None,
                "score": score,
                "best_candidate": best_candidate,
                "second_score": second_score,
                "margin": margin,
                "accepted": accepted,
                "reason": reason,
                "candidates": diagnostic_candidates,
                "excluded_codes": sorted(claimed_before_slot),
                "icon_image": icon_region.copy(),
            })

        if selected:
            claimed_before_slot.add(selected["code"])

    if max_results is not None and max_results > 0:
        detected = detected[-max_results:]
    if return_diagnostics:
        return detected, diagnostics
    return detected


def _match_detected_boxes(
    icon_boxes,
    assets,
    match_threshold,
    include_defaults,
    max_results,
    mode,
    phash_candidates=None,
    hybrid_margin=0.0,
    verbose=False,
    hybrid_weights=None,
    return_diagnostics=False,
    debug_dir=None,
    coordinate_offset=(0, 0),
    slot_offset=0,
):
    detected = []
    diagnostics = []
    matched_codes = set()
    edge_weight, gray_weight, hash_weight = hybrid_weights or (
        HYBRID_EDGE_WEIGHT,
        HYBRID_GRAY_WEIGHT,
        HYBRID_HASH_WEIGHT,
    )
    if mode == "hybrid":
        if any(weight < 0 for weight in (edge_weight, gray_weight, hash_weight)):
            raise ValueError("Hybrid weights must be non-negative.")
        if not np.isclose(edge_weight + gray_weight + hash_weight, 1.0, atol=1e-6):
            raise ValueError("Hybrid weights must sum to 1.0.")
    
    # โฟลเดอร์สำหรับเซฟรูประหว่างทำงาน
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    for idx, (y, x, width, height, icon_region) in enumerate(icon_boxes, start=1):
        excluded_codes = sorted(matched_codes)
        available_codes = [
            code for code in assets.templates
            if code not in matched_codes and code in assets.strategems_by_code
        ]
        query_features = None
        phash_ranks = {}
        phash_candidate_count = 0

        if mode in {"hybrid", "new"}:
            if mode == "hybrid":
                query_features = build_query_features(icon_region)
                query_hash = query_features["hash"]
            else:
                query_hash = image_phash(icon_region)
            hash_ranked_codes = sorted(
                available_codes,
                key=lambda code: hamming_distance(query_hash, assets.template_features[code]["hash"]),
            )
            phash_candidate_count = len(hash_ranked_codes)
            phash_ranks = {code: rank for rank, code in enumerate(hash_ranked_codes, start=1)}
            if phash_candidates is not None and 0 < phash_candidates < len(hash_ranked_codes):
                available_codes = hash_ranked_codes[:phash_candidates]
            else:
                available_codes = hash_ranked_codes

        best_score = match_threshold
        second_score = -1.0
        best_entry = None
        best_extra = {}
        scored_candidates = [] if return_diagnostics else None

        for code in available_codes:
            if mode == "old":
                result = old_template_match(icon_region, assets.templates[code])
            elif mode == "hybrid":
                result = hybrid_template_match(
                    query_features,
                    assets.template_features[code],
                    edge_weight=edge_weight,
                    gray_weight=gray_weight,
                    hash_weight=hash_weight,
                )
            else:
                result = new_template_match(icon_region, assets.template_features[code])

            if return_diagnostics:
                scored_candidates.append({
                    "code": code,
                    "name": assets.strategems_by_code[code]["name"],
                    "score": float(result["score"]),
                    "edge_score": result.get("edge_score"),
                    "gray_score": result.get("gray_score"),
                    "hash_score": result.get("hash_score"),
                    "phash_rank": phash_ranks.get(code),
                })

            if result["score"] > best_score:
                second_score = best_score
                best_score = result["score"]
                best_entry = assets.strategems_by_code[code]
                best_extra = result
            elif result["score"] > second_score:
                second_score = result["score"]

        diagnostic_candidates = (
            sorted(scored_candidates, key=lambda item: item["score"], reverse=True)[:MAX_DIAGNOSTIC_CANDIDATES]
            if return_diagnostics else []
        )
        best_candidate = diagnostic_candidates[0] if diagnostic_candidates else None

        # -------------------------------------------------------------
        # ระบบ Save ภาพแบบ Replace (ลบของเก่าทิ้ง เซฟของใหม่ทับตามหมายเลข Slot)
        # 1. ค้นหาและลบภาพเก่าของ Slot นี้ทิ้งก่อน
        if debug_dir:
            for existing_file in os.listdir(debug_dir):
                if existing_file.startswith(f"slot_{idx}_"):
                    try:
                        os.remove(os.path.join(debug_dir, existing_file))
                    except OSError:
                        pass

        # 2. เซฟภาพใหม่ด้วยชื่อที่ระบุสถานะชัดเจน
        if not best_entry:
            mismatch_filename = None
            if debug_dir:
                mismatch_filename = os.path.join(debug_dir, f"slot_{idx}_mismatch.png")
                cv2.imwrite(mismatch_filename, icon_region)
            if verbose:
                suffix = f" (saved to {mismatch_filename})" if mismatch_filename else ""
                print(f"[{mode}] icon {idx}: no match (best score: {best_score:.3f}){suffix}")
            if return_diagnostics:
                diagnostics.append({
                    "slot": idx + slot_offset,
                    "box": {"x": int(x + coordinate_offset[0]), "y": int(y + coordinate_offset[1]), "width": int(width), "height": int(height)},
                    "predicted_code": None,
                    "predicted_name": None,
                    "score": best_candidate["score"] if best_candidate else None,
                    "best_candidate": best_candidate,
                    "second_score": float(second_score) if second_score >= 0 else None,
                    "margin": None,
                    "accepted": False,
                    "reason": "below_threshold",
                    "candidates": diagnostic_candidates,
                    "phash_rank_by_code": phash_ranks,
                    "phash_candidate_count": phash_candidate_count,
                    "excluded_codes": excluded_codes,
                    "icon_image": icon_region.copy(),
                })
            continue

        margin = best_score - second_score
        if mode == "hybrid" and second_score >= match_threshold and margin < hybrid_margin:
            ambiguous_filename = None
            if debug_dir:
                ambiguous_filename = os.path.join(debug_dir, f"slot_{idx}_ambiguous_{best_entry['code']}.png")
                cv2.imwrite(ambiguous_filename, icon_region)
            if verbose:
                suffix = f" (saved to {ambiguous_filename})" if ambiguous_filename else ""
                print(
                    f"[{mode}] icon {idx}: ambiguous {best_entry['name']} "
                    f"({best_score:.3f}, margin {margin:.3f}){suffix}"
                )
            if return_diagnostics:
                diagnostics.append({
                    "slot": idx + slot_offset,
                    "box": {"x": int(x + coordinate_offset[0]), "y": int(y + coordinate_offset[1]), "width": int(width), "height": int(height)},
                    "predicted_code": best_entry["code"],
                    "predicted_name": best_entry["name"],
                    "score": float(best_score),
                    "second_score": float(second_score),
                    "margin": float(margin),
                    "accepted": False,
                    "reason": "ambiguous",
                    "candidates": diagnostic_candidates,
                    "phash_rank_by_code": phash_ranks,
                    "phash_candidate_count": phash_candidate_count,
                    "excluded_codes": excluded_codes,
                    "icon_image": icon_region.copy(),
                })
            continue

        # กรณี Match สำเร็จ
        if debug_dir:
            match_filename = os.path.join(debug_dir, f"slot_{idx}_match_{best_entry['code']}.png")
            cv2.imwrite(match_filename, icon_region)
        # -------------------------------------------------------------

        matched_codes.add(best_entry["code"])
        if not include_defaults and is_default_strategem(best_entry):
            if verbose:
                print(f"[{mode}] icon {idx}: skipped default {best_entry['name']} ({best_score:.3f})")
            if return_diagnostics:
                diagnostics.append({
                    "slot": idx + slot_offset,
                    "box": {"x": int(x + coordinate_offset[0]), "y": int(y + coordinate_offset[1]), "width": int(width), "height": int(height)},
                    "predicted_code": best_entry["code"],
                    "predicted_name": best_entry["name"],
                    "score": float(best_score),
                    "second_score": float(second_score),
                    "margin": float(margin),
                    "accepted": False,
                    "reason": "default_filtered",
                    "candidates": diagnostic_candidates,
                    "phash_rank_by_code": phash_ranks,
                    "phash_candidate_count": phash_candidate_count,
                    "excluded_codes": excluded_codes,
                    "icon_image": icon_region.copy(),
                })
            continue

        entry = best_entry.copy()
        entry["confidence"] = best_score
        entry["detector"] = mode
        entry["match_scale"] = best_extra.get("scale")
        if mode == "hybrid":
            entry["edge_score"] = best_extra.get("edge_score")
            entry["gray_score"] = best_extra.get("gray_score")
            entry["hash_score"] = best_extra.get("hash_score")
            entry["match_margin"] = margin
        detected.append(entry)
        if return_diagnostics:
            diagnostics.append({
                "slot": idx + slot_offset,
                "box": {"x": int(x + coordinate_offset[0]), "y": int(y + coordinate_offset[1]), "width": int(width), "height": int(height)},
                "predicted_code": best_entry["code"],
                "predicted_name": best_entry["name"],
                "score": float(best_score),
                "second_score": float(second_score),
                "margin": float(margin),
                "accepted": True,
                "reason": "matched",
                "candidates": diagnostic_candidates,
                "phash_rank_by_code": phash_ranks,
                "phash_candidate_count": phash_candidate_count,
                "excluded_codes": excluded_codes,
                "icon_image": icon_region.copy(),
            })

        if verbose:
            extra = ""
            if mode == "hybrid":
                extra = (
                    f" edge={entry['edge_score']:.3f}"
                    f" gray={entry['gray_score']:.3f}"
                    f" hash={entry['hash_score']:.3f}"
                    f" margin={entry['match_margin']:.3f}"
                )
            print(f"[{mode}] icon {idx}: matched {entry['name']} ({best_score:.3f}){extra}")

    if max_results is None or max_results <= 0:
        limited_detected = detected
    else:
        limited_detected = detected[-max_results:] if len(detected) > max_results else detected
    if return_diagnostics:
        return limited_detected, diagnostics
    return limited_detected
