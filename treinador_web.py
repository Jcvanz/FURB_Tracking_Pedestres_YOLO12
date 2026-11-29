"""
Auto-Treinador Web Local — Detecção Assistida Multi-Escala/Filtros + Treinamento YOLO12
Roda localmente em http://127.0.0.1:8765 usando apenas bibliotecas já instaladas no projeto.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
import random
import re
import shutil
import threading
import time
import traceback
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".ultralytics")

import cv2
import numpy as np
import torch
import yaml
from torchvision.ops import nms
from ultralytics import YOLO

# Diretórios do projeto
DATASET_DIR = ROOT / "dataset"
RAW_IMAGES_DIR = DATASET_DIR / "imagens_brutas"
ANNOTATED_DIR = DATASET_DIR / "anotado"
WEB_APPROVED_IMG = ANNOTATED_DIR / "web_studio" / "images"
WEB_APPROVED_LAB = ANNOTATED_DIR / "web_studio" / "labels"
QUEUE_DIR = DATASET_DIR / "web_fila"
QUEUE_IMG_DIR = QUEUE_DIR / "images"
MANIFEST_PATH = QUEUE_DIR / "manifest.json"
WEB_STATIC_DIR = ROOT / "web_treinador"
VIDEOS_DIRS = [ROOT / "video", ROOT / "videos"]
FINETUNED_WEIGHTS = ROOT / "modelos" / "yolo12_pessoas.pt"
BASE_WEIGHTS = ROOT / "yolo12m.pt"


def ensure_dirs():
    for d in (DATASET_DIR, ANNOTATED_DIR, WEB_APPROVED_IMG, WEB_APPROVED_LAB, QUEUE_DIR, QUEUE_IMG_DIR, WEB_STATIC_DIR):
        d.mkdir(parents=True, exist_ok=True)


# =====================================================================
#  1. FILTROS DE PROCESSAMENTO DIGITAL DE IMAGENS
# =====================================================================
def apply_clahe_lab(bgr: np.ndarray) -> np.ndarray:
    """Realça contraste local em sombras e áreas estouradas preservando cores."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def apply_shadow_gamma_sharp(bgr: np.ndarray, gamma: float = 0.62) -> np.ndarray:
    """Abre sombras escuras (roupas pretas/árvores) + nitidez Unsharp Mask."""
    lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
    bright = cv2.LUT(bgr, lut)
    blur = cv2.GaussianBlur(bright, (0, 0), sigmaX=1.4)
    return cv2.addWeighted(bright, 1.35, blur, -0.35, 0)


def apply_crisp_contrast(bgr: np.ndarray) -> np.ndarray:
    """Aumenta definição de bordas para micro-silhuetas distantes na quadra/fundo."""
    clahe_img = apply_clahe_lab(bgr)
    blur = cv2.GaussianBlur(clahe_img, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(clahe_img, 1.5, blur, -0.5, 0)


# =====================================================================
#  2. MOTOR MULTI-ESCALA + FILTROS + META DE CONTAGEM (N PESSOAS)
# =====================================================================
class DeepPersonHunter:
    def __init__(self):
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device == "cuda"
        self.primary_model: YOLO | None = None
        self.primary_name: str = ""
        self.secondary_model: YOLO | None = None
        self.load_models()

    def load_models(self):
        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if FINETUNED_WEIGHTS.exists():
                self.primary_model = YOLO(str(FINETUNED_WEIGHTS))
                self.primary_model.to(self.device)
                self.primary_name = f"yolo12_pessoas.pt (treinado)"
                if BASE_WEIGHTS.exists():
                    self.secondary_model = YOLO(str(BASE_WEIGHTS))
                    self.secondary_model.to(self.device)
            else:
                w = str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolo12m.pt"
                self.primary_model = YOLO(w)
                self.primary_model.to(self.device)
                self.primary_name = Path(w).name
                self.secondary_model = None
            print(f"[Hunter] Modelo principal: {self.primary_name} | Dispositivo: {self.device.upper()}")

    def _predict_single(self, model: YOLO, img: np.ndarray, imgsz: int, conf: float, flip: bool = False):
        H, W = img.shape[:2]
        inp = cv2.flip(img, 1) if flip else img
        res = model.predict(
            inp, classes=[0], conf=conf, iou=0.80, imgsz=imgsz,
            device=self.device, verbose=False
        )[0].boxes
        xyxy = res.xyxy.cpu().numpy().reshape(-1, 4).copy()
        scores = res.conf.cpu().numpy().reshape(-1).copy()
        if flip and len(xyxy):
            x1 = W - xyxy[:, 2]
            x2 = W - xyxy[:, 0]
            xyxy[:, 0], xyxy[:, 2] = x1, x2
        return xyxy, scores

    def _predict_tiled(self, model: YOLO, img: np.ndarray, cols: int, rows: int, overlap: float, imgsz: int, conf: float):
        H, W = img.shape[:2]
        tw = min(W, int(W / cols * (1.0 + overlap)))
        th = min(H, int(H / rows * (1.0 + overlap)))
        crops, offsets = [], []
        for ty in np.linspace(0, max(0, H - th), rows).astype(int):
            for tx in np.linspace(0, max(0, W - tw), cols).astype(int):
                crops.append(img[ty:ty + th, tx:tx + tw])
                offsets.append((int(tx), int(ty)))
        preds = model.predict(
            crops, classes=[0], conf=conf, iou=0.80, imgsz=imgsz,
            device=self.device, verbose=False
        )
        all_xy, all_sc = [], []
        for r, (tx, ty) in zip(preds, offsets):
            xy = r.boxes.xyxy.cpu().numpy().reshape(-1, 4).copy()
            if len(xy):
                xy[:, [0, 2]] += tx
                xy[:, [1, 3]] += ty
                all_xy.append(xy)
                all_sc.append(r.boxes.conf.cpu().numpy().reshape(-1))
        if not all_xy:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        return np.concatenate(all_xy, axis=0), np.concatenate(all_sc, axis=0)

    @staticmethod
    def _geometry_plausibility(xyxy: np.ndarray, W: int, H: int) -> np.ndarray:
        """Avalia se a proporção/tamanho da caixa parece uma pessoa real no enquadramento da praça."""
        if not len(xyxy):
            return np.zeros(0, np.float32)
        bw = np.maximum(xyxy[:, 2] - xyxy[:, 0], 1.0)
        bh = np.maximum(xyxy[:, 3] - xyxy[:, 1], 1.0)
        ar = bh / bw  # pessoa em pé ~1.8-3.8; sentada/bicicleta/criança ~0.85-1.8
        mult = np.ones(len(xyxy), dtype=np.float32)
        mult[(bw < 6) | (bh < 11)] *= 0.15
        mult[(bh > H * 0.55) | (bw > W * 0.35)] *= 0.20
        mult[ar < 0.65] *= 0.35
        mult[(ar >= 0.65) & (ar < 0.90)] *= 0.78
        mult[ar > 5.2] *= 0.45
        return mult

    def _fuse_candidates(self, pass_outputs: list[tuple[str, float, np.ndarray, np.ndarray]], W: int, H: int):
        """Agrupa detecções de múltiplas escalas/filtros por consenso (Weighted Boxes Fusion)."""
        items = []
        for stage_idx, (stage_name, weight, xyxy, scores) in enumerate(pass_outputs):
            for box, sc in zip(xyxy, scores):
                items.append((float(sc) * weight, float(sc), stage_idx, stage_name, box.astype(np.float32)))
        if not items:
            return []
        items.sort(key=lambda x: x[0], reverse=True)

        clusters = []  # cada cluster guarda caixas que apontam para a mesma pessoa
        for w_sc, raw_sc, s_idx, s_name, box in items:
            best_ci, best_iou = -1, 0.46
            for ci, cl in enumerate(clusters):
                ref = cl["mean_box"]
                ix1, iy1 = max(box[0], ref[0]), max(box[1], ref[1])
                ix2, iy2 = min(box[2], ref[2]), min(box[3], ref[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0:
                    continue
                area_a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                area_b = max(1.0, (ref[2] - ref[0]) * (ref[3] - ref[1]))
                iou = inter / (area_a + area_b - inter)
                if iou > best_iou:
                    best_iou, best_ci = iou, ci
            if best_ci < 0:
                clusters.append({
                    "boxes": [box], "weights": [w_sc], "raw_scores": [raw_sc],
                    "stages": {s_idx}, "stage_names": [s_name], "mean_box": box.copy()
                })
            else:
                cl = clusters[best_ci]
                cl["boxes"].append(box)
                cl["weights"].append(w_sc)
                cl["raw_scores"].append(raw_sc)
                cl["stages"].add(s_idx)
                if s_name not in cl["stage_names"]:
                    cl["stage_names"].append(s_name)
                ws = np.asarray(cl["weights"], dtype=np.float32)[:, None]
                bxs = np.stack(cl["boxes"], axis=0)
                cl["mean_box"] = (bxs * ws).sum(axis=0) / ws.sum()

        boxes_arr = np.stack([c["mean_box"] for c in clusters], axis=0)
        geom = self._geometry_plausibility(boxes_arr, W, H)

        fused = []
        for cl, gm in zip(clusters, geom):
            max_raw = float(max(cl["raw_scores"]))
            max_w = float(max(cl["weights"]))
            votes = len(cl["stages"])
            # Bônus de consenso quando diferentes escalas/filtros concordam no mesmo ponto
            consensus = min(0.99, (max_w + 0.045 * (votes - 1)) * float(gm))
            b = cl["mean_box"]
            x1 = float(np.clip(b[0], 0, W - 1))
            y1 = float(np.clip(b[1], 0, H - 1))
            x2 = float(np.clip(b[2], x1 + 2, W))
            y2 = float(np.clip(b[3], y1 + 2, H))
            fused.append({
                "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                "conf": round(max_raw, 3),
                "score": round(consensus, 3),
                "votes": int(votes),
                "sources": cl["stage_names"][:3],
            })

        # NMS final anti-duplicata (evita 2 caixas na mesma pessoa ao buscar N pessoas)
        if len(fused) > 1:
            bx_t = torch.tensor([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in fused], dtype=torch.float32)
            sc_t = torch.tensor([d["score"] for d in fused], dtype=torch.float32)
            keep = nms(bx_t, sc_t, 0.42).tolist()
            fused = [fused[i] for i in keep]

        fused.sort(key=lambda d: d["score"], reverse=True)
        return fused

    def hunt(self, bgr: np.ndarray, expected_count: int | None = None,
             conf_threshold: float = 0.38, deep_mode: bool = False, status_cb=None):
        """
        Executa a busca de pessoas na imagem.
        - Se expected_count for informado (ex.: 7), escala automaticamente para filtros e super-resolução
          caso o passe inicial ache menos de N pessoas, retornando os Top N candidatos mais plausíveis.
        """
        if expected_count is not None and expected_count <= 0:
            return {"boxes": [], "passes_used": ["negativo_manual (0 pessoas)"], "found_high": 0}

        H, W = bgr.shape[:2]
        base_conf = 0.04 if (expected_count is not None or deep_mode) else max(0.08, conf_threshold * 0.45)
        pass_outputs = []
        passes_used = []

        with self.lock:
            pm = self.primary_model
            sm = self.secondary_model

            if status_cb:
                status_cb("Passagem 1/3: Original 1280px + Espelhamento")
            xy, sc = self._predict_single(pm, bgr, imgsz=1280, conf=base_conf, flip=False)
            pass_outputs.append(("orig_1280", 1.00, xy, sc))
            xy_f, sc_f = self._predict_single(pm, bgr, imgsz=1280, conf=base_conf, flip=True)
            pass_outputs.append(("flip_1280", 0.96, xy_f, sc_f))
            passes_used += ["Original 1280px", "Flip TTA"]

            if status_cb:
                status_cb("Passagem 2/3: Zoom em Blocos 2x2 (960px)")
            xy_t2, sc_t2 = self._predict_tiled(pm, bgr, cols=2, rows=2, overlap=0.22, imgsz=960, conf=base_conf)
            pass_outputs.append(("tiles_2x2", 1.00, xy_t2, sc_t2))
            passes_used.append("Blocos 2x2")

            if status_cb:
                status_cb("Passagem 3/3: Filtro CLAHE (Contraste Local)")
            clahe_bgr = apply_clahe_lab(bgr)
            xy_cl, sc_cl = self._predict_single(pm, clahe_bgr, imgsz=1280, conf=base_conf, flip=False)
            pass_outputs.append(("clahe_1280", 0.95, xy_cl, sc_cl))
            passes_used.append("Filtro CLAHE")

            fused = self._fuse_candidates(pass_outputs, W, H)
            confident_now = sum(1 for d in fused if d["score"] >= conf_threshold)
            need_deep = deep_mode or (expected_count is not None and len(fused) < expected_count) or (
                expected_count is not None and confident_now < expected_count
            )

            if need_deep:
                if status_cb:
                    status_cb("Busca Profunda: Filtro Sombra/Gamma + Nitidez (1600px)")
                shadow_bgr = apply_shadow_gamma_sharp(bgr, gamma=0.62)
                xy_sh, sc_sh = self._predict_single(pm, shadow_bgr, imgsz=1600, conf=0.035, flip=False)
                pass_outputs.append(("gamma_1600", 0.92, xy_sh, sc_sh))
                passes_used.append("Gamma+Nitidez 1600px")

                if status_cb:
                    status_cb("Busca Profunda: Super-Zoom 3x3 com Realce de Bordas")
                crisp_bgr = apply_crisp_contrast(bgr)
                xy_t3, sc_t3 = self._predict_tiled(pm, crisp_bgr, cols=3, rows=3, overlap=0.25, imgsz=960, conf=0.035)
                pass_outputs.append(("tiles_3x3_crisp", 0.93, xy_t3, sc_t3))
                passes_used.append("Super-Zoom 3x3 + Nitidez")

                if sm is not None:
                    if status_cb:
                        status_cb("Busca Profunda: Ensemble com YOLO12m Base")
                    xy_b, sc_b = self._predict_single(sm, clahe_bgr, imgsz=1280, conf=0.05, flip=False)
                    pass_outputs.append(("yolo12m_base", 0.88, xy_b, sc_b))
                    passes_used.append("Ensemble YOLO12m")

                fused = self._fuse_candidates(pass_outputs, W, H)

        # Seleção final: por meta N (se pedida) ou por limiar automático
        selected = []
        if expected_count is not None:
            for idx, d in enumerate(fused[:expected_count]):
                d = dict(d)
                d["tier"] = "alta" if d["score"] >= conf_threshold else "busca_extra"
                selected.append(d)
        else:
            for d in fused:
                if d["score"] >= conf_threshold:
                    d = dict(d)
                    d["tier"] = "alta"
                    selected.append(d)

        return {
            "boxes": selected,
            "passes_used": passes_used,
            "total_candidates_pool": len(fused),
            "found_high": sum(1 for b in selected if b["tier"] == "alta"),
        }


# =====================================================================
#  3. GERENCIADOR DE FILA, DATASET E TREINAMENTO EM BACKGROUND
# =====================================================================
class StudioState:
    def __init__(self, hunter: DeepPersonHunter):
        self.hunter = hunter
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}
        self.order: list[str] = []
        self.queue_status = {
            "running": False, "current_id": None, "current_stage": "",
            "done": 0, "total": 0, "conf_threshold": 0.38, "deep_mode": False,
        }
        self.train_status = {
            "running": False, "phase": "idle", "epoch": 0, "total_epochs": 50,
            "precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0,
            "message": "Pronto para treinar.", "finished_at": None, "error": None,
        }
        self._stop_queue = False
        self._load_manifest()

    def _load_manifest(self):
        if MANIFEST_PATH.exists():
            try:
                data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
                for it in data.get("items", []):
                    iid = it["id"]
                    if (QUEUE_IMG_DIR / it["filename"]).exists():
                        self.items[iid] = it
                        self.order.append(iid)
            except Exception as exc:
                print("[Manifest] Aviso ao ler manifest:", exc)

    def _save_manifest(self):
        with self.lock:
            payload = {"items": [self.items[i] for i in self.order if i in self.items]}
            tmp = MANIFEST_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(MANIFEST_PATH)

    def existing_annotated_stems(self) -> set[str]:
        """Retorna os nomes (stems) que já possuem anotação salva (CVAT ou Web Studio)."""
        stems = set()
        if ANNOTATED_DIR.exists():
            for zp in ANNOTATED_DIR.glob("*.zip"):
                try:
                    with zipfile.ZipFile(zp) as z:
                        for n in z.namelist():
                            if n.endswith(".txt") and "labels" in n:
                                stems.add(Path(n).stem)
                except Exception:
                    pass
            skip = {"train.txt", "val.txt", "test.txt", "obj.names", "obj.data"}
            for tp in ANNOTATED_DIR.rglob("*.txt"):
                if tp.name.lower() not in skip:
                    stems.add(tp.stem)
        return stems

    def add_image_bytes(self, filename: str, raw_bytes: bytes, expected_count: int | None = None) -> dict | None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        H, W = img.shape[:2]
        safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(filename).stem)[:80] or f"img_{int(time.time()*1000)}"
        iid = safe_stem
        k = 1
        with self.lock:
            while iid in self.items:
                k += 1
                iid = f"{safe_stem}_{k}"
            fname = f"{iid}.jpg"
            cv2.imwrite(str(QUEUE_IMG_DIR / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            entry = {
                "id": iid, "filename": fname, "orig_name": filename,
                "width": int(W), "height": int(H),
                "expected_count": expected_count,
                "status": "pending",        # pending | hunting | review | approved
                "boxes": [], "passes_used": [],
                "created_at": round(time.time(), 1),
            }
            self.items[iid] = entry
            self.order.append(iid)
        self._save_manifest()
        return entry

    def import_from_raw_folder(self, limit: int = 40) -> int:
        if not RAW_IMAGES_DIR.exists():
            return 0
        already = self.existing_annotated_stems() | set(self.items.keys())
        candidates = [p for p in sorted(RAW_IMAGES_DIR.glob("*.jpg")) if p.stem not in already]
        added = 0
        for p in candidates[:limit]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            iid = p.stem
            fname = f"{iid}.jpg"
            shutil.copy(p, QUEUE_IMG_DIR / fname)
            with self.lock:
                if iid in self.items:
                    continue
                self.items[iid] = {
                    "id": iid, "filename": fname, "orig_name": p.name,
                    "width": int(W), "height": int(H),
                    "expected_count": None, "status": "pending",
                    "boxes": [], "passes_used": [], "created_at": round(time.time(), 1),
                }
                self.order.append(iid)
                added += 1
        if added:
            self._save_manifest()
        return added

    def extract_from_video(self, video_name: str, count: int = 25) -> int:
        vpath = None
        for d in VIDEOS_DIRS:
            if d.exists() and (d / video_name).exists():
                vpath = d / video_name
                break
        if vpath is None:
            return 0
        cap = cv2.VideoCapture(str(vpath))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f <= 0 or not cap.read()[0]:
            cap.release()
            return 0
        already = self.existing_annotated_stems() | set(self.items.keys())
        # Escolhe frames espaçados que ainda não foram anotados
        grid = np.linspace(30, max(31, total_f - 30), count * 3).astype(int)
        added = 0
        for f_idx in grid:
            if added >= count:
                break
            stem = f"{vpath.stem}_f{int(f_idx):06d}"
            if stem in already:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            H, W = fr.shape[:2]
            fname = f"{stem}.jpg"
            cv2.imwrite(str(QUEUE_IMG_DIR / fname), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with self.lock:
                self.items[stem] = {
                    "id": stem, "filename": fname, "orig_name": fname,
                    "width": int(W), "height": int(H),
                    "expected_count": None, "status": "pending",
                    "boxes": [], "passes_used": [], "created_at": round(time.time(), 1),
                }
                self.order.append(stem)
                already.add(stem)
                added += 1
        cap.release()
        if added:
            self._save_manifest()
        return added

    def hunt_one(self, iid: str, expected_count: int | None = None,
                 conf_threshold: float = 0.38, deep_mode: bool = False) -> dict | None:
        with self.lock:
            it = self.items.get(iid)
            if not it:
                return None
            if expected_count is not None:
                it["expected_count"] = expected_count if expected_count >= 0 else None
            exp = it["expected_count"]
            it["status"] = "hunting"
            img_path = QUEUE_IMG_DIR / it["filename"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return None

        def _cb(stage_txt):
            self.queue_status["current_stage"] = stage_txt

        res = self.hunter.hunt(bgr, expected_count=exp, conf_threshold=conf_threshold,
                               deep_mode=deep_mode, status_cb=_cb)
        with self.lock:
            it = self.items[iid]
            it["boxes"] = res["boxes"]
            it["passes_used"] = res["passes_used"]
            it["status"] = "review"
        self._save_manifest()
        return it

    def start_batch_hunt(self, conf_threshold: float = 0.38, deep_mode: bool = False, rerun_review: bool = False):
        if self.queue_status["running"]:
            return False
        targets = [
            iid for iid in self.order
            if self.items[iid]["status"] == "pending" or (rerun_review and self.items[iid]["status"] == "review")
        ]
        if not targets:
            return False
        self._stop_queue = False
        self.queue_status.update({
            "running": True, "done": 0, "total": len(targets),
            "conf_threshold": conf_threshold, "deep_mode": deep_mode, "current_stage": "Iniciando..."
        })

        def _worker():
            try:
                for idx, iid in enumerate(targets):
                    if self._stop_queue or iid not in self.items:
                        break
                    self.queue_status["current_id"] = iid
                    self.hunt_one(iid, expected_count=None, conf_threshold=conf_threshold, deep_mode=deep_mode)
                    self.queue_status["done"] = idx + 1
            finally:
                self.queue_status.update({"running": False, "current_id": None, "current_stage": ""})

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def stop_batch_hunt(self):
        self._stop_queue = True

    def save_and_approve(self, iid: str, boxes: list[dict] | None = None, approve: bool = True) -> dict | None:
        with self.lock:
            it = self.items.get(iid)
            if not it:
                return None
            if boxes is not None:
                it["boxes"] = boxes
            W, H = it["width"], it["height"]
            src_img = QUEUE_IMG_DIR / it["filename"]
            if approve:
                it["status"] = "approved"
                shutil.copy(src_img, WEB_APPROVED_IMG / f"{iid}.jpg")
                lines = []
                for b in it["boxes"]:
                    x1, y1 = float(b["x1"]), float(b["y1"])
                    x2, y2 = float(b["x2"]), float(b["y2"])
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    cx = np.clip(((x1 + x2) / 2.0) / W, 0.0, 1.0)
                    cy = np.clip(((y1 + y2) / 2.0) / H, 0.0, 1.0)
                    bw = np.clip((x2 - x1) / W, 0.0, 1.0)
                    bh = np.clip((y2 - y1) / H, 0.0, 1.0)
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                (WEB_APPROVED_LAB / f"{iid}.txt").write_text("\n".join(lines), encoding="utf-8")
        self._save_manifest()
        return it

    def delete_item(self, iid: str) -> bool:
        with self.lock:
            it = self.items.pop(iid, None)
            if not it:
                return False
            if iid in self.order:
                self.order.remove(iid)
            p = QUEUE_IMG_DIR / it["filename"]
            if p.exists():
                p.unlink()
        self._save_manifest()
        return True

    # -----------------------------------------------------------------
    #  TREINAMENTO INTEGRADO (CVAT + WEB STUDIO -> modelos/yolo12_pessoas.pt)
    # -----------------------------------------------------------------
    def dataset_counts(self) -> dict:
        web_labs = list(WEB_APPROVED_LAB.glob("*.txt")) if WEB_APPROVED_LAB.exists() else []
        all_stems = self.existing_annotated_stems()
        raw_count = len(list(RAW_IMAGES_DIR.glob("*.jpg"))) if RAW_IMAGES_DIR.exists() else 0
        videos = []
        for d in VIDEOS_DIRS:
            if d.exists():
                for vp in sorted(d.iterdir()):
                    if vp.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                        videos.append(vp.name)
        return {
            "total_annotated_dataset": len(all_stems),
            "web_approved": len(web_labs),
            "cvat_or_other": max(0, len(all_stems) - len(web_labs)),
            "raw_unannotated_available": max(0, raw_count - len(all_stems)),
            "videos": videos,
            "active_model": self.hunter.primary_name,
            "device": self.hunter.device.upper() + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""),
        }

    def start_training(self, epochs: int = 50, imgsz: int = 960, batch: int = 2) -> tuple[bool, str]:
        if self.train_status["running"]:
            return False, "Já existe um treinamento em andamento."
        if self.queue_status["running"]:
            return False, "Aguarde ou pause a fila de detecção antes de iniciar o treino."

        self.train_status.update({
            "running": True, "phase": "preparing", "epoch": 0, "total_epochs": epochs,
            "precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0,
            "message": "Descompactando e montando dataset treino/validação...", "error": None,
        })

        def _train_worker():
            stop_monitor = threading.Event()
            try:
                # 1) Descompactar eventuais ZIPs em dataset/anotado
                for zp in list(ANNOTATED_DIR.glob("*.zip")):
                    dest = ANNOTATED_DIR / zp.stem
                    if not dest.exists():
                        with zipfile.ZipFile(zp, "r") as z:
                            z.extractall(dest)

                # 2) Coletar todas as imagens + labels (CVAT + Web Studio)
                img_roots = [r for r in (RAW_IMAGES_DIR, ANNOTATED_DIR, QUEUE_IMG_DIR) if r.exists()]
                imgs = {p.stem: p for r in img_roots for p in r.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
                skip_txt = {"train.txt", "val.txt", "test.txt", "obj.names", "obj.data"}
                # Web Studio tem prioridade se o usuário re-anotou uma mesma imagem
                labs = {}
                for tp in sorted(ANNOTATED_DIR.rglob("*.txt")):
                    if tp.parent.name != "pre_anotacoes" and tp.name.lower() not in skip_txt:
                        labs[tp.stem] = tp
                for tp in sorted(WEB_APPROVED_LAB.glob("*.txt")):
                    labs[tp.stem] = tp

                pairs = []
                for stem, lp in labs.items():
                    ip = imgs.get(stem)
                    if ip is None:
                        continue
                    lines = [ln for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                    ok = True
                    for ln in lines:
                        parts = ln.split()
                        if len(parts) != 5 or int(float(parts[0])) != 0 or not all(0 <= float(v) <= 1 for v in parts[1:]):
                            ok = False
                            break
                    if ok:
                        pairs.append((ip, lp))

                if len(pairs) < 12:
                    raise RuntimeError(f"Apenas {len(pairs)} imagens anotadas válidas encontradas (mínimo recomendado: 12).")

                # Divisão por blocos de 60s para evitar vazamento entre frames vizinhos
                blocks = {}
                for ip, lp in pairs:
                    m = re.match(r"(.+)_f(\d+)$", ip.stem)
                    key = (m.group(1), int(m.group(2)) // 1800) if m else (ip.stem, 0)
                    blocks.setdefault(key, []).append((ip, lp))
                keys = sorted(blocks)
                random.Random(42).shuffle(keys)
                val_keys, cnt = set(), 0
                for k in keys:
                    if cnt >= 0.2 * len(pairs) and len(val_keys) >= 1:
                        break
                    val_keys.add(k)
                    cnt += len(blocks[k])

                yolo_root = DATASET_DIR / "yolo"
                if yolo_root.exists():
                    shutil.rmtree(yolo_root)
                for k, items_k in blocks.items():
                    sp = "val" if k in val_keys else "train"
                    (yolo_root / "images" / sp).mkdir(parents=True, exist_ok=True)
                    (yolo_root / "labels" / sp).mkdir(parents=True, exist_ok=True)
                    for ip, lp in items_k:
                        shutil.copy(ip, yolo_root / "images" / sp / ip.name)
                        shutil.copy(lp, yolo_root / "labels" / sp / f"{ip.stem}.txt")

                data_yaml = yolo_root / "data.yaml"
                data_yaml.write_text(yaml.safe_dump({
                    "path": str(yolo_root.resolve()), "train": "images/train", "val": "images/val", "names": {0: "person"}
                }), encoding="utf-8")

                ntr = len(list((yolo_root / "images" / "train").glob("*")))
                nva = len(list((yolo_root / "images" / "val").glob("*")))
                self.train_status.update({
                    "phase": "training",
                    "message": f"Treinando com {len(pairs)} imagens (treino={ntr}, val={nva}) em {imgsz}px...",
                })

                run_dir = ROOT / "runs" / "pessoas_yolo12_web"
                csv_log = run_dir / "results.csv"
                if csv_log.exists():
                    csv_log.unlink()

                # Monitor de results.csv em tempo real
                def _monitor():
                    while not stop_monitor.is_set():
                        if csv_log.exists():
                            try:
                                rows = list(csv.DictReader(csv_log.read_text(encoding="utf-8").splitlines()))
                                if rows:
                                    last = {k.strip(): v.strip() for k, v in rows[-1].items() if k}
                                    ep = int(float(last.get("epoch", 0)))
                                    pr = float(last.get("metrics/precision(B)", 0))
                                    rc = float(last.get("metrics/recall(B)", 0))
                                    m50 = float(last.get("metrics/mAP50(B)", 0))
                                    m95 = float(last.get("metrics/mAP50-95(B)", 0))
                                    self.train_status.update({
                                        "epoch": ep, "precision": round(pr, 3), "recall": round(rc, 3),
                                        "map50": round(m50, 3), "map50_95": round(m95, 3),
                                        "message": f"Época {ep}/{epochs} — Precisão {pr*100:.1f}% | Recall {rc*100:.1f}% | mAP50 {m50*100:.1f}%",
                                    })
                            except Exception:
                                pass
                        stop_monitor.wait(2.0)

                threading.Thread(target=_monitor, daemon=True).start()

                with self.hunter.lock:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    base_w = str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolo12m.pt"
                    train_model = YOLO(base_w)
                    res = train_model.train(
                        data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                        patience=15, freeze=10, cache="ram",
                        device=0 if torch.cuda.is_available() else "cpu",
                        project=str((ROOT / "runs").resolve()), name="pessoas_yolo12_web",
                        exist_ok=True, workers=0, seed=42, plots=True, verbose=True,
                    )
                    best_pt = Path(res.save_dir) / "weights" / "best.pt"
                    FINETUNED_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(best_pt, FINETUNED_WEIGHTS)

                stop_monitor.set()
                self.hunter.load_models()
                self.train_status.update({
                    "running": False, "phase": "done", "epoch": epochs,
                    "finished_at": time.strftime("%H:%M:%S"),
                    "message": f"Treino concluído! Novo modelo salvo em modelos/yolo12_pessoas.pt e recarregado.",
                })
            except Exception as exc:
                stop_monitor.set()
                traceback.print_exc()
                self.train_status.update({
                    "running": False, "phase": "error", "error": str(exc),
                    "message": f"Erro no treino: {exc}",
                })

        threading.Thread(target=_train_worker, daemon=True).start()
        return True, "Treinamento iniciado em segundo plano!"


# =====================================================================
#  4. SERVIDOR HTTP LOCAL
# =====================================================================
HUNTER: DeepPersonHunter | None = None
STATE: StudioState | None = None


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # silencia spam de polling no console

    def _send_json(self, obj, status=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            html_file = WEB_STATIC_DIR / "index.html"
            raw = html_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/state":
            items_lite = [
                {
                    "id": STATE.items[i]["id"],
                    "orig_name": STATE.items[i]["orig_name"],
                    "width": STATE.items[i]["width"],
                    "height": STATE.items[i]["height"],
                    "expected_count": STATE.items[i]["expected_count"],
                    "status": STATE.items[i]["status"],
                    "num_boxes": len(STATE.items[i]["boxes"]),
                }
                for i in STATE.order if i in STATE.items
            ]
            self._send_json({
                "items": items_lite,
                "queue": STATE.queue_status,
                "train": STATE.train_status,
                "counts": STATE.dataset_counts(),
            })
            return

        if path.startswith("/api/item/"):
            iid = urllib.parse.unquote(path[len("/api/item/"):])
            it = STATE.items.get(iid)
            if not it:
                self._send_json({"error": "Item não encontrado"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(it)
            return

        if path.startswith("/api/image/"):
            iid = urllib.parse.unquote(path[len("/api/image/"):])
            it = STATE.items.get(iid)
            if not it:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            img_p = QUEUE_IMG_DIR / it["filename"]
            if not img_p.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = img_p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()

            if path == "/api/upload":
                files = body.get("files", [])
                added = []
                for f in files:
                    name = f.get("name", "frame.jpg")
                    b64 = f.get("data", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    exp = f.get("expected_count")
                    exp_val = int(exp) if exp not in (None, "") else None
                    ent = STATE.add_image_bytes(name, base64.b64decode(b64), expected_count=exp_val)
                    if ent:
                        added.append(ent["id"])
                self._send_json({"ok": True, "added": added, "count": len(added)})
                return

            if path == "/api/import_raw":
                limit = int(body.get("limit", 40))
                n = STATE.import_from_raw_folder(limit=limit)
                self._send_json({"ok": True, "added": n})
                return

            if path == "/api/extract_video":
                vname = body.get("video", "")
                cnt = int(body.get("count", 25))
                n = STATE.extract_from_video(vname, count=cnt)
                self._send_json({"ok": True, "added": n})
                return

            if path == "/api/hunt_one":
                iid = body["id"]
                exp = body.get("expected_count")
                exp_val = int(exp) if exp not in (None, "") else -1
                if exp in (None, ""):
                    with STATE.lock:
                        if iid in STATE.items:
                            STATE.items[iid]["expected_count"] = None
                    exp_val = None
                conf = float(body.get("conf_threshold", 0.38))
                deep = bool(body.get("deep_mode", True))
                it = STATE.hunt_one(iid, expected_count=exp_val, conf_threshold=conf, deep_mode=deep)
                self._send_json({"ok": it is not None, "item": it})
                return

            if path == "/api/set_expected":
                iid = body["id"]
                exp = body.get("expected_count")
                with STATE.lock:
                    if iid in STATE.items:
                        STATE.items[iid]["expected_count"] = int(exp) if exp not in (None, "") else None
                STATE._save_manifest()
                self._send_json({"ok": True})
                return

            if path == "/api/hunt_batch":
                conf = float(body.get("conf_threshold", 0.38))
                deep = bool(body.get("deep_mode", False))
                rerun = bool(body.get("rerun_review", False))
                started = STATE.start_batch_hunt(conf_threshold=conf, deep_mode=deep, rerun_review=rerun)
                self._send_json({"ok": started})
                return

            if path == "/api/stop_batch":
                STATE.stop_batch_hunt()
                self._send_json({"ok": True})
                return

            if path == "/api/save_item":
                iid = body["id"]
                boxes = body.get("boxes")
                approve = bool(body.get("approve", True))
                it = STATE.save_and_approve(iid, boxes=boxes, approve=approve)
                self._send_json({"ok": it is not None, "item": it})
                return

            if path == "/api/approve_all_ready":
                ids = [i for i in STATE.order if STATE.items[i]["status"] == "review"]
                for iid in ids:
                    STATE.save_and_approve(iid, boxes=None, approve=True)
                self._send_json({"ok": True, "approved": len(ids)})
                return

            if path == "/api/delete_item":
                ok = STATE.delete_item(body["id"])
                self._send_json({"ok": ok})
                return

            if path == "/api/clear_approved_queue":
                ids = [i for i in list(STATE.order) if STATE.items[i]["status"] == "approved"]
                for iid in ids:
                    STATE.delete_item(iid)
                self._send_json({"ok": True, "removed": len(ids)})
                return

            if path == "/api/train":
                epochs = int(body.get("epochs", 50))
                imgsz = int(body.get("imgsz", 960))
                batch = int(body.get("batch", 2))
                ok, msg = STATE.start_training(epochs=epochs, imgsz=imgsz, batch=batch)
                self._send_json({"ok": ok, "message": msg})
                return

            self._send_json({"error": "Rota desconhecida"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True):
    global HUNTER, STATE
    ensure_dirs()
    print("=" * 68)
    print(" AUTO-TREINADOR WEB YOLO12 — DETECÇÃO MULTI-FILTRO & CONTAGEM ALVO")
    print("=" * 68)
    HUNTER = DeepPersonHunter()
    STATE = StudioState(HUNTER)
    server = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}"
    print(f"\n[ONLINE] Acesse no navegador: {url}")
    print("         Pressione Ctrl+C neste terminal para encerrar.\n")
    if open_browser:
        try:
            import webbrowser
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando servidor...")
        server.server_close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    main(host=args.host, port=args.port, open_browser=not args.no_browser)
