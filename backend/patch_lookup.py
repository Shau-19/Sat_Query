"""Filename -> precomputed-feature resolution for uploaded imagery.

This is the documented bypass for the real (unwired) ResNet50 stage: the
real pipeline is raw image -> ResNet50 -> pooled/spatial feature -> rest of
the model (see README / bitemporal_engine.py's own note). This module
stands in for that first stage only — given the filenames a caller
uploaded, it recovers which known patch they belong to and returns that
patch's already-computed feature vector/map, exactly as if a live ResNet50
had just produced it from the uploaded pixels.

Matching is filename-only (never pixel content), by design — see the
project's upload-flow discussion. Real BigEarthNet band filenames are the
patch identifier plus a trailing band/polarization suffix:
    S2 band file:  <patch_id>_<BAND>.<ext>      e.g. ..._T35WPN_11_09_B04.tif
    S1 band file:  <s1_name>_<VV|VH>.<ext>      e.g. ..._35WPN_11_9_VV.tif
Stripping the known suffix list recovers the patch_id/s1_name to look up.

Nothing about this module is visible to end users — the frontend must
never surface patch_id, s1_name, alias, or any "which curated patch did
this match" detail in its copy (see main.py upload endpoints' docstrings).
"""

import base64
import os
import pickle
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)).rsplit(os.sep, 1)[0]
FEAT_DIM = 2048

_S2_BAND_SUFFIX_RE = re.compile(r"_(B0[1-9]|B1[0-2]|B8A)$", re.IGNORECASE)
_S1_BAND_SUFFIX_RE = re.compile(r"_(VV|VH)$", re.IGNORECASE)


def _strip_ext(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0]


def _strip_band_suffix(stem: str) -> Optional[tuple]:
    """Returns (sensor, base_identifier) or None if no known band suffix matches."""
    m = _S2_BAND_SUFFIX_RE.search(stem)
    if m:
        return "s2", stem[: m.start()]
    m = _S1_BAND_SUFFIX_RE.search(stem)
    if m:
        return "s1", stem[: m.start()]
    return None


class PatchNotRecognized(Exception):
    """Raised when uploaded filenames don't resolve to a known patch, or
    files claiming the same sensor disagree on which patch they belong to."""


@dataclass
class ResolvedVqa:
    s1_feat: list
    s2_feat: list
    metadata: dict
    rgb_data_uri: Optional[str] = None


@dataclass
class ResolvedBitemporal:
    t1_feat: list
    t2_feat: list


class PatchLookup:
    """Loads every known patch_id/s1_name -> feature-vector mapping once at
    startup, from whichever sample CSVs/pickles are present in the project
    root, plus img_id -> feature-map mapping for bi-temporal."""

    def __init__(self, project_root: str = PROJECT_ROOT):
        self._vqa_by_patch_id: dict[str, dict] = {}
        self._vqa_by_s1_name: dict[str, dict] = {}
        self._vqa_alias_to_patch_id: dict[str, str] = {}
        self._bitemporal_by_img_id: dict[str, dict] = {}
        self._bitemporal_alias_to_img_id: dict[str, str] = {}
        self._rgb_data_uri_by_patch_id: dict[str, str] = {}

        self._load_rgb_previews(os.path.dirname(os.path.abspath(__file__)))
        self._load_vqa_sources(project_root)
        self._load_vqa_alias_index(project_root)
        self._load_bitemporal_source(project_root)
        self._load_bitemporal_alias_index(project_root)

    def _load_vqa_alias_index(self, root: str):
        """patch_images/patch_index.csv renames each curated patch's
        exported band files to a human-readable alias (e.g. Finland_Spring)
        instead of the raw patch_id/s1_name — load that mapping so uploads
        using either naming convention resolve correctly."""
        path = os.path.join(root, "patch_images", "patch_index.csv")
        if not os.path.exists(path):
            return
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            alias = row.get("alias")
            patch_id = row.get("patch_id")
            if isinstance(alias, str) and isinstance(patch_id, str):
                self._vqa_alias_to_patch_id[alias] = patch_id

    def _load_rgb_previews(self, backend_dir: str):
        """Real RGB composite PNGs, one per patch_id, used only to enrich
        the response after a successful match — never used for matching
        itself (matching stays filename-only, see module docstring)."""
        rgb_dir = os.path.join(backend_dir, "static", "rgb")
        if not os.path.isdir(rgb_dir):
            return
        for fname in os.listdir(rgb_dir):
            if not fname.lower().endswith(".png"):
                continue
            patch_id = os.path.splitext(fname)[0]
            with open(os.path.join(rgb_dir, fname), "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")
            self._rgb_data_uri_by_patch_id[patch_id] = f"data:image/png;base64,{encoded}"

    def _load_vqa_sources(self, root: str):
        csv_names = [
            "multi_query_image_sample_dataframe.csv",
            "bounding_box_sample_dataframe.csv",
            "binary_sample_dataframe.csv",
            "mcq_sample_dataframe.csv",
            "captioning_sample_dataframe.csv",
            "random_sample_dataframe.csv",
        ]
        for name in csv_names:
            path = os.path.join(root, name)
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            for _, row in df.iterrows():
                patch_id = row.get("patch_id")
                s1_name = row.get("s1_name")
                if not isinstance(patch_id, str) or not isinstance(s1_name, str):
                    continue
                if patch_id in self._vqa_by_patch_id:
                    continue  # first source wins; features are identical per patch across files
                s1_feat = _parse_feat(row.get("s1_features"))
                s2_feat = _parse_feat(row.get("s2_features"))
                if s1_feat is None or s2_feat is None:
                    continue
                metadata = {
                    key: row.get(key)
                    for key in ("country", "season", "climate_zone", "latitude", "longitude")
                    if pd.notna(row.get(key))
                }
                entry = {
                    "patch_id": patch_id, "s1_name": s1_name,
                    "s1_feat": s1_feat, "s2_feat": s2_feat, "metadata": metadata,
                }
                self._vqa_by_patch_id[patch_id] = entry
                self._vqa_by_s1_name[s1_name] = entry

    def _load_bitemporal_source(self, root: str):
        path = os.path.join(root, "cdvqa_features_200_subset.pkl")
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            df = pickle.load(f)
        for _, row in df.iterrows():
            img_id = str(row["img_id"])
            self._bitemporal_by_img_id[img_id] = {
                "t1_feat": np.asarray(row["feature_maps_img1"], dtype=float).tolist(),
                "t2_feat": np.asarray(row["feature_maps_img2"], dtype=float).tolist(),
            }

    def _load_bitemporal_alias_index(self, root: str):
        """bitemporal_images/patch_index.csv renames each demo pair's files
        to a human-readable alias (e.g. change_to_what_buildings_before.png)
        instead of the raw numeric img_id — load that mapping so uploads
        using either naming convention resolve correctly."""
        path = os.path.join(root, "bitemporal_images", "patch_index.csv")
        if not os.path.exists(path):
            return
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            alias = row.get("alias")
            img_id = row.get("img_id")
            if isinstance(alias, str) and pd.notna(img_id):
                self._bitemporal_alias_to_img_id[alias] = str(img_id)

    def resolve_vqa_upload(self, filenames: list[str]) -> ResolvedVqa:
        """filenames: every uploaded file's name (any mix of S1/S2 band
        files). Resolves to one patch's s1_feat/s2_feat pair."""
        s2_patch_ids, s1_names = set(), set()
        for name in filenames:
            stem = _strip_ext(name)
            parsed = _strip_band_suffix(stem)
            if parsed is None:
                raise PatchNotRecognized(f"Could not recognize file: {name!r}")
            sensor, base = parsed
            (s2_patch_ids if sensor == "s2" else s1_names).add(base)

        if len(s2_patch_ids) > 1 or len(s1_names) > 1:
            raise PatchNotRecognized("Uploaded files do not all belong to the same image.")

        patch_id = next(iter(s2_patch_ids), None)
        s1_name = next(iter(s1_names), None)

        entry = None
        if patch_id is not None:
            entry = self._vqa_by_patch_id.get(patch_id)
            if entry is None:
                # not a raw patch_id — try it as an alias (e.g. "Finland_Spring")
                aliased_patch_id = self._vqa_alias_to_patch_id.get(patch_id)
                if aliased_patch_id is not None:
                    entry = self._vqa_by_patch_id.get(aliased_patch_id)
        if entry is None and s1_name is not None:
            entry = self._vqa_by_s1_name.get(s1_name)
            if entry is None:
                aliased_patch_id = self._vqa_alias_to_patch_id.get(s1_name)
                if aliased_patch_id is not None:
                    entry = self._vqa_by_patch_id.get(aliased_patch_id)
        if entry is None:
            raise PatchNotRecognized("This image was not recognized.")

        # if both S1 and S2 were uploaded, confirm they're the same real pair
        # — s1_name may itself be an alias (aliased exports share one alias
        # across both sensors), so compare via the resolved entry either way.
        if patch_id is not None and s1_name is not None:
            same_s1 = entry["s1_name"] == s1_name or self._vqa_alias_to_patch_id.get(s1_name) == entry["patch_id"]
            if not same_s1:
                raise PatchNotRecognized("The uploaded S1 and S2 images do not match the same location.")

        zeros = [0.0] * FEAT_DIM
        s1_feat = entry["s1_feat"] if s1_name is not None else zeros
        s2_feat = entry["s2_feat"] if patch_id is not None else zeros
        # RGB is an optical (S2) product — only attach it when S2 was
        # genuinely part of this upload, never for an S1-only request
        # (otherwise it implies an optical image was analyzed when it wasn't).
        rgb_data_uri = self._rgb_data_uri_by_patch_id.get(entry["patch_id"]) if patch_id is not None else None
        return ResolvedVqa(
            s1_feat=s1_feat, s2_feat=s2_feat,
            metadata=entry.get("metadata") or {}, rgb_data_uri=rgb_data_uri,
        )

    def resolve_bitemporal_upload(self, before_filenames: list[str], after_filenames: list[str]) -> ResolvedBitemporal:
        """Resolves a before/after image-pair upload to its feature maps.
        Matches either on the numeric img_id embedded in the raw demo
        filenames, or on the human-readable alias used by
        bitemporal_images/ (e.g. change_to_what_buildings_before.png) via
        patch_index.csv's alias->img_id mapping."""
        before_id = self._resolve_img_id(before_filenames)
        after_id = self._resolve_img_id(after_filenames)
        if before_id is None or after_id is None or before_id != after_id:
            raise PatchNotRecognized("These images were not recognized as a matching before/after pair.")

        entry = self._bitemporal_by_img_id.get(before_id)
        if entry is None:
            raise PatchNotRecognized("This image pair was not recognized.")
        return ResolvedBitemporal(t1_feat=entry["t1_feat"], t2_feat=entry["t2_feat"])

    def _resolve_img_id(self, filenames: list[str]) -> Optional[str]:
        numeric_id = _extract_img_id(filenames)
        if numeric_id is not None:
            return numeric_id
        # fall back to matching the aliased naming convention: strip a
        # trailing _before/_after suffix and look up the resulting alias.
        aliases = set()
        for name in filenames:
            stem = _strip_ext(name)
            alias = re.sub(r"_(before|after)$", "", stem, flags=re.IGNORECASE)
            aliases.add(alias)
        if len(aliases) != 1:
            return None
        return self._bitemporal_alias_to_img_id.get(next(iter(aliases)))


def _parse_feat(cell) -> Optional[list]:
    if cell is None:
        return None
    if isinstance(cell, str):
        import ast
        try:
            return ast.literal_eval(cell)
        except (ValueError, SyntaxError):
            return None
    return None


_IMG_ID_RE = re.compile(r"(\d+)")


def _extract_img_id(filenames: list[str]) -> Optional[str]:
    """Demo before/after files are named <img_id>_<extra>.png (see the raw
    exported_images zip) -- take the leading numeric id, requiring all
    uploaded files to agree."""
    ids = set()
    for name in filenames:
        stem = _strip_ext(name)
        m = _IMG_ID_RE.match(stem)
        if m:
            ids.add(m.group(1))
    return next(iter(ids)) if len(ids) == 1 else None
