"""Fit a bounded static mudra recognizer on the *original*, CC-BY-SA source.

Inputs and checkpoints stay in gitignored local storage. This is not music-driven
training, 3D movement supervision, or a subject-held-out evaluation.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"backend"))
from app.motion.mudra import landmark_features, mirror_features  # noqa: E402

SOURCE_URL = "https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset"
LICENSE = "CC-BY-SA-4.0"
LABELS = {"pathaka", "tripathaka", "ardhachandran", "alapadmam", "mukulam", "mushti", "sikharam", "suchi"}
IMAGE = re.compile(r"^([A-Za-z]+)_(\d+)\.(?:jpeg|jpg)$", re.IGNORECASE)
BLOCK = 48


def file_digest(file: Path) -> str:
    h=sha256()
    with file.open("rb") as f:
        for b in iter(lambda:f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def fold(label: str, index: int) -> str:
    """Hold out numerical blocks. Numbering is not verified performer identity."""
    phase = int(sha256(label.encode()).hexdigest()[:3], 16) % 5
    within=index % BLOCK
    if within<5 or within>=BLOCK-5:
        return "guard"
    return "test" if (index//BLOCK+phase)%5==1 else "train"


def diff_hash(img: Image.Image) -> bytes:
    pixels=np.array(ImageOps.grayscale(img).resize((9,8),Image.Resampling.LANCZOS))
    return np.packbits((pixels[:,1:] >= pixels[:,:-1]).reshape(-1)).tobytes()


def pick(archive: zipfile.ZipFile, seed: int, per_class: int):
    members=archive.infolist()
    licenses=[m for m in members if PurePosixPath(m.filename).name.lower() in ("licence","license","license.md","license.txt")]
    if not licenses or not any(
        b"Attribution-ShareAlike 4.0 International" in archive.read(m)
        for m in licenses if m.file_size<300_000
    ):
        raise ValueError("Expected the rights holder's original CC BY-SA archive, not an MIT-labelled mirror")
    chosen=defaultdict(list)
    for m in members:
        match=IMAGE.fullmatch(PurePosixPath(m.filename).name)
        if not match or m.file_size>1_500_000:
            continue
        label,index=match[1].lower(),int(match[2])
        if label in LABELS:
            group=fold(label,index)
            if group!="guard":chosen[(label,group)].append(m)
    if set(k[0] for k in chosen) != LABELS:
        raise ValueError("Requested public archive classes could not be verified")
    rng=np.random.default_rng(seed)
    result={}
    for key,group in sorted(chosen.items()):
        group=sorted(group,key=lambda item:item.filename)
        select=per_class if key[-1]=="train" else max(20,per_class//3)
        result[key]=[group[int(i)] for i in rng.permutation(len(group))[:select]]
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--landmarker",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--per-class",type=int,default=90)
    p.add_argument("--seed",type=int,default=209)
    args=p.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to((ROOT/"data").resolve()) or out==ROOT/"data":
        raise ValueError("Model and report must stay in a scoped directory under local data/")
    if out.exists() or not 30<=args.per_class<=240:
        raise ValueError("Choose a new output directory and 30–240 training examples per class")
    archive_hash=file_digest(args.archive)
    if archive_hash.lower()!=args.sha256.lower():
        raise ValueError("Archive does not match the pinned verified local snapshot")

    options=vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.landmarker)),
        running_mode=vision.RunningMode.IMAGE,num_hands=1,
        min_hand_detection_confidence=.4,min_hand_presence_confidence=.4,
    )
    failures=Counter()
    encoded={"train":[],"test":[]}
    started=datetime.now(timezone.utc)
    with zipfile.ZipFile(args.archive) as z, vision.HandLandmarker.create_from_options(options) as det:
        candidates=pick(z,args.seed,args.per_class)
        for (label,split),rows in candidates.items():
            for m in rows:
                bl=z.read(m)
                try:
                    im=Image.open(BytesIO(bl)).convert("RGB")
                    perceptual=diff_hash(im)
                    im.thumbnail((320,320))
                    result=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.asarray(im)))
                except (ValueError,RuntimeError,OSError):
                    failures["decode_or_detect"]+=1
                    continue
                if not result.hand_landmarks:
                    failures["no_hand"]+=1;continue
                feature=landmark_features([[lm.x,lm.y,lm.z] for lm in result.hand_landmarks[0]])
                if feature is None:
                    failures["nonfinite_or_degenerate"]+=1;continue
                encoded[split].append((label,sha256(bl).digest(),perceptual,feature))
            print(f"{split} {label}: {len(rows)} reviewed inputs, {len(encoded[split])} accepted total",flush=True)

    train=encoded["train"]
    duplicate={(key,hash_val) for key,_,hash_val,_ in train}
    exact={digest for _,digest,_,_ in train}
    test=[row for row in encoded["test"] if row[1] not in exact and (row[0],row[2]) not in duplicate]
    if set(row[0] for row in train)!=LABELS or set(row[0] for row in test)!=LABELS:
        raise RuntimeError("Missing held-out or training class after duplicate filtering")
    X=np.stack([v for row in train for v in (row[3],mirror_features(row[3]))])
    y=[row[0] for row in train for _ in range(2)]
    M=np.stack([r[3] for r in test])
    yt=[row[0] for row in test]
    model=Pipeline([("scale",StandardScaler()),("classifier",LogisticRegression(max_iter=900,C=2.0,random_state=args.seed))])
    model.fit(X,y)
    P=(model.predict_proba(M)+model.predict_proba(np.stack([mirror_features(f) for f in M])))*.5
    detected=model.classes_[np.argmax(P,axis=1)]
    metrics={
        "balanced_accuracy":float(balanced_accuracy_score(yt,detected)),
        "macro_f1":float(f1_score(yt,detected,average="macro")),
        "per_class":classification_report(yt,detected,output_dict=True,zero_division=0),
        "no_information_balanced_accuracy":1/len(LABELS),
        "training_unique_images":len(train),
        "evaluation_images":len(test),
        "suspected_duplicates_removed":len(encoded["test"])-len(test),
        "failures":dict(failures),
    }
    report={
        "scope":"static single-hand mudra recognition pilot only, not generation, motion, expression, or professional-quality evidence",
        "source_author":"Jisha Raj R", "source":SOURCE_URL,"source_license":LICENSE,
        "archive_sha256":archive_hash,"landmarker_sha256":file_digest(args.landmarker),
        "labels":sorted(LABELS),"grouping":"filename number blocks with boundary guards; participants unknown; not performer-held-out",
        "started":started.isoformat(),"finished":datetime.now(timezone.utc).isoformat(),
        "seed":args.seed,"metrics":metrics,"release":"local only; no images, derived features, or weights published",
    }
    out.mkdir(parents=True)
    joblib.dump(model,out/"static-hand-pilot.joblib")
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k!="per_class"}),flush=True)
    print("VERDICT: PASS — local static pilot fit and evaluated on held-out filename blocks",flush=True)


if __name__=="__main__":
    main()
