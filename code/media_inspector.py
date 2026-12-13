"""Multimodal creative inspector with thread-safe disk & memory caching."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import CACHE_DIR, DATASET_DIR
from gemini_client import GeminiClient


class MediaInspector:
    """Inspects creative images and videos via Gemini multimodal API with caching."""

    def __init__(
        self,
        gemini: GeminiClient,
        dataset_dir: Path = DATASET_DIR,
        cache_path: Optional[Path] = None,
    ) -> None:
        self.gemini = gemini
        self.dataset_dir = dataset_dir
        self.cache_path = cache_path or (CACHE_DIR / "media_descriptions.json")
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.is_file():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def describe_media(self, media_rel_path: Optional[str], case_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return a structured visual/timestamped description for an image or video asset."""
        if not media_rel_path:
            return None
        with self._lock:
            if media_rel_path in self._cache:
                return self._cache[media_rel_path]

        full_path = self.dataset_dir / media_rel_path
        if not full_path.is_file():
            return {"media_path": media_rel_path, "error": "file_not_found"}

        is_video = full_path.suffix.lower() in (".mp4", ".mov", ".webm")
        prompt = (
            "Inspect this ad creative carefully and return a JSON object with:\n"
            '- "media_type": "video" or "image"\n'
            '- "visible_text": list of exact on-screen text strings, headlines, labels, prices, badges, or disclaimers\n'
            '- "language": primary language(s) shown in the visual\n'
            '- "visual_summary": concise objective description of people, objects, product colors/finishes, UI screens, and setting\n'
        )
        if is_video:
            prompt += (
                '- "timeline": list of objects {"start_sec": number, "end_sec": number, "scene": string, "on_screen_text": string} '
                "covering the full video from 0s to end so every distinct shot, prompt, UI screen, product close-up, and CTA is timestamped.\n"
            )
        else:
            prompt += '- "key_details": list of notable composition or product details (e.g., tilted dresser, open drawers, shoe color, edition label, cup count).\n'

        parts = [
            self.gemini.encode_file_part(full_path),
            {"text": prompt},
        ]
        res = self.gemini.generate_json(
            parts=parts,
            system_instruction="You are a precise creative QA inspector. Report only what is visibly/audibly present in the asset.",
            temperature=0.0,
            max_output_tokens=2048,
            purpose="creative_inspection",
            case_id=case_id,
        )
        desc = res["data"]
        if isinstance(desc, list):
            desc = desc[0] if (desc and isinstance(desc[0], dict)) else {"details": desc}
        elif not isinstance(desc, dict):
            desc = {"visual_summary": str(desc)}
        desc["media_path"] = media_rel_path

        with self._lock:
            self._cache[media_rel_path] = desc
            self._save_cache()
        return desc

    def check_trafficking_compliance(
        self,
        case_id: str,
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate candidate ads against placement trafficking handoff requirements using multimodal evidence."""
        trafficking_candidates = [
            c for c in candidates
            if c.get("trafficking_note") and self._is_trafficking_rule(c["trafficking_note"])
        ]
        if not trafficking_candidates:
            return {}

        parts: List[Dict[str, Any]] = []
        attached_media: set[str] = set()
        candidate_summaries: List[Dict[str, Any]] = []

        for c in trafficking_candidates:
            ad = c.get("ad", {})
            mpath = ad.get("media_path")
            if mpath and mpath not in attached_media:
                full_path = self.dataset_dir / mpath
                if full_path.is_file():
                    parts.append({"text": f"[Media asset for {mpath}]"})
                    parts.append(self.gemini.encode_file_part(full_path))
                    attached_media.add(mpath)
            segs = [
                {
                    "start_sec": round(s["segment_start_ms"] / 1000.0, 2),
                    "end_sec": round(s["segment_end_ms"] / 1000.0, 2),
                    "playbacks_at_start": s["playbacks_at_start"],
                    "playbacks_at_end": s["playbacks_at_end"],
                    "cta_clicks": s["cta_clicks"],
                }
                for s in c.get("video_segments", [])
            ]
            candidate_summaries.append({
                "scope_id": c["scope_id"],
                "ad_variant_id": c["ad_id"],
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": mpath,
                "played_video_segments": segs,
                "trafficking_requirement": c["trafficking_note"],
                "scope_language": c.get("scope", {}).get("language"),
            })

        prompt = (
            "Check each candidate ad variant below against its `trafficking_requirement` using the attached media asset(s), "
            "`played_video_segments` timestamps (if video segments are present, judge ONLY the footage within that played window!), "
            "`ad_copy`, and `cta`.\n\n"
            "Candidates:\n"
            + json.dumps(candidate_summaries, ensure_ascii=False, indent=2)
            + "\n\nReturn a JSON object:\n"
            '{"results": [{"scope_id": "...", "ad_variant_id": "...", "slot_compliant": true/false, '
            '"reason": "short factual explanation", "citation": "exact timestamp, visual detail, or copy phrase"}]}'
        )
        parts.append({"text": prompt})

        res = self.gemini.generate_json(
            parts=parts,
            system_instruction=(
                "You are a strict ad-trafficking compliance reviewer. Inspect the actual image/video and copy carefully. "
                "When video segments specify a played window, verify whether the required visual appears inside those exact timestamps."
            ),
            temperature=0.0,
            max_output_tokens=2048,
            purpose="trafficking_check",
            case_id=case_id,
        )

        out: Dict[str, Dict[str, Any]] = {}
        raw_data = res["data"]
        items = raw_data if isinstance(raw_data, list) else raw_data.get("results", []) if isinstance(raw_data, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            key = f"{item.get('scope_id')}::{item.get('ad_variant_id')}"
            out[key] = {
                "slot_compliant": bool(item.get("slot_compliant", True)),
                "reason": item.get("reason", ""),
                "citation": item.get("citation", ""),
            }
        return out

    @staticmethod
    def _is_trafficking_rule(reason_text: str) -> bool:
        low = reason_text.lower()
        return any(
            kw in low
            for kw in (
                "trafficking handoff",
                "slot requires",
                "slot needs",
                "do not ship",
                "must see",
                "is available if",
                "outside this slot",
                "is reserved for",
                "cleared only if",
                "cleared only the",
                "is cleared for",
                "requires a visible",
                "requires the ",
                "cannot substitute",
                "cannot be used in this booking",
                "must fit the slot",
            )
        )
