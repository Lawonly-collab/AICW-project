"""
SafeFace core engine
Modules: 1) Detection  2) Hash registry (privacy-preserving matching)
         3) Evidence packaging  4) Takedown generator
         5) Victim support triage  6) Case database
"""
import datetime as dt
import hashlib
import io
import json
import sqlite3
import uuid
import cv2
import numpy as np
from PIL import ExifTags, Image, ImageChops

try:
    import imagehash
except ModuleNotFoundError as exc:
    if exc.name != "imagehash":
        raise

    class _Hash:
        def __init__(self, value: int):
            self.value = value

        def __str__(self) -> str:
            return f"{self.value:016x}"

        def __sub__(self, other) -> int:
            return (self.value ^ other.value).bit_count()

    class _ImageHashFallback:
        @staticmethod
        def _hash(bits) -> _Hash:
            value = 0
            for bit in np.asarray(bits, dtype=bool).flat:
                value = (value << 1) | int(bit)
            return _Hash(value)

        @classmethod
        def phash(cls, img: Image.Image) -> _Hash:
            gray = np.asarray(img.convert("L").resize((32, 32)), dtype=np.float32)
            low_freq = cv2.dct(gray)[:8, :8]
            return cls._hash(low_freq > np.median(low_freq[1:, :]))

        @classmethod
        def dhash(cls, img: Image.Image) -> _Hash:
            gray = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
            return cls._hash(gray[:, 1:] > gray[:, :-1])

        @classmethod
        def whash(cls, img: Image.Image) -> _Hash:
            # Average-hash approximation when the imagehash package is absent.
            gray = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
            return cls._hash(gray > gray.mean())

        @staticmethod
        def hex_to_hash(value: str) -> _Hash:
            return _Hash(int(value, 16))

    imagehash = _ImageHashFallback()

DB_PATH = "safeface.db"

# ----------------------------------------------------------------------
# STEP 1: DEEPFAKE DETECTION (forensic heuristics + optional ML model)
# ----------------------------------------------------------------------
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def ela_score(img: Image.Image, quality: int = 90) -> float:
    """Error Level Analysis: re-compress and measure residual. 0..1"""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(img.convert("RGB"), Image.open(buf))
    arr = np.asarray(diff, dtype=np.float32)
    return float(np.clip(arr.mean() / 12.0, 0, 1))


def frequency_score(img: Image.Image) -> float:
    """GAN/diffusion images often show abnormal high-frequency energy. 0..1"""
    g = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = mag.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    high = mag[r > 0.35 * h].sum() / (mag.sum() + 1e-9)
    return float(np.clip((high - 0.02) / 0.10, 0, 1))


def face_consistency(img: Image.Image) -> dict:
    """Compare sharpness of face region vs. rest of the image (blend seams)."""
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return {"faces": 0, "score": 0.0}
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    lap = lambda a: cv2.Laplacian(a, cv2.CV_64F).var()
    face_s = lap(gray[y:y + h, x:x + w])
    mask = np.ones_like(gray, bool)
    mask[y:y + h, x:x + w] = False
    bg = gray.copy(); bg[~mask] = 0
    bg_s = lap(bg) if mask.any() else face_s
    ratio = abs(np.log((face_s + 1) / (bg_s + 1)))
    return {"faces": int(len(faces)), "score": float(np.clip(ratio / 2.5, 0, 1))}


def ml_score(img: Image.Image):
    """Optional pretrained detector. Returns None if transformers unavailable."""
    try:
        from transformers import pipeline
        if not hasattr(ml_score, "pipe"):
            ml_score.pipe = pipeline(
                "image-classification",
                model="dima806/deepfake_vs_real_image_detection",  # swap for any detector
            )
        for r in ml_score.pipe(img.convert("RGB")):
            if "fake" in r["label"].lower():
                return float(r["score"])
        return 0.0
    except Exception:
        return None


def detect(img: Image.Image) -> dict:
    ela, freq, face = ela_score(img), frequency_score(img), face_consistency(img)
    ml = ml_score(img)
    if ml is not None:
        risk = 0.6 * ml + 0.15 * ela + 0.15 * freq + 0.10 * face["score"]
    else:
        risk = 0.35 * ela + 0.35 * freq + 0.30 * face["score"]
    label = "HIGH" if risk >= 0.65 else "MEDIUM" if risk >= 0.40 else "LOW"
    return {
        "risk_score": round(float(risk), 3), "risk_level": label,
        "ela": round(ela, 3), "frequency": round(freq, 3),
        "face_consistency": round(face["score"], 3), "faces_found": face["faces"],
        "ml_fake_probability": None if ml is None else round(ml, 3),
        "note": "Indicative only. Not proof; confirm with a forensic expert.",
    }


# ----------------------------------------------------------------------
# STEP 2: PRIVACY-PRESERVING HASH REGISTRY (like StopNCII: store hashes, not images)
# ----------------------------------------------------------------------
def perceptual_hashes(img: Image.Image) -> dict:
    return {
        "phash": str(imagehash.phash(img)),
        "dhash": str(imagehash.dhash(img)),
        "whash": str(imagehash.whash(img)),
    }


def hash_distance(h1: str, h2: str) -> int:
    return imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2)


def match_registry(img: Image.Image, threshold: int = 10) -> list:
    hs, hits = perceptual_hashes(img), []
    for row in _db().execute("SELECT case_id, phash, dhash FROM registry"):
        d = min(hash_distance(hs["phash"], row[1]), hash_distance(hs["dhash"], row[2]))
        if d <= threshold:
            hits.append({"case_id": row[0], "distance": int(d)})
    return sorted(hits, key=lambda x: x["distance"])


# ----------------------------------------------------------------------
# STEP 3: EVIDENCE PACKAGE (tamper-evident, image not stored)
# ----------------------------------------------------------------------
def extract_exif(img: Image.Image) -> dict:
    out = {}
    try:
        for k, v in (img.getexif() or {}).items():
            out[ExifTags.TAGS.get(k, str(k))] = str(v)[:100]
    except Exception:
        pass
    return out


def build_evidence(file_bytes: bytes, img: Image.Image, detection: dict,
                   source_url: str = "", platform: str = "") -> dict:
    pkg = {
        "evidence_id": str(uuid.uuid4()),
        "collected_at_utc": dt.datetime.utcnow().isoformat() + "Z",
        "sha256": hashlib.sha256(file_bytes).hexdigest(),
        "file_size_bytes": len(file_bytes),
        "dimensions": img.size,
        "perceptual_hashes": perceptual_hashes(img),
        "exif": extract_exif(img),
        "detection": detection,
        "source_url": source_url,
        "platform": platform,
    }
    pkg["package_digest"] = hashlib.sha256(
        json.dumps(pkg, sort_keys=True, default=str).encode()).hexdigest()
    return pkg


# ----------------------------------------------------------------------
# STEP 4: TAKEDOWN NOTICE GENERATOR (India-oriented; verify with legal counsel)
# ----------------------------------------------------------------------
PLATFORM_CHANNELS = {
    "Instagram/Facebook (Meta)": "Report > Nudity/Sexual activity > Non-consensual intimate imagery; also StopNCII.org",
    "YouTube (Google)": "Report > Sexual content / Privacy complaint form",
    "X (Twitter)": "Report > Abuse > Non-consensual nudity; Private information policy",
    "Telegram": "abuse@telegram.org and in-app report",
    "Other / Website host": "Contact page, abuse@ domain, WHOIS host; Google 'Results about you' removal",
}


def takedown_notice(platform: str, url: str, evidence: dict, name: str, contact: str) -> str:
    return f"""Subject: URGENT - Removal of non-consensual synthetic (deepfake) imagery - {platform}

To the Grievance Officer / Trust & Safety Team,

I, {name}, am the person depicted in / targeted by synthetic media hosted at:
  {url}

The content is a digitally manipulated image created and shared without my consent.
It constitutes technology-facilitated gender-based violence and violates your
policy on non-consensual intimate imagery / impersonation.

Applicable law (for counsel to confirm):
 - IT Act 2000: s.66C & 66D (identity theft/impersonation), s.66E (privacy), s.67 / 67A (obscene / sexually explicit material)
 - IT (Intermediary Guidelines) Rules 2021, Rule 3(2)(b): removal within 24 hours of a complaint for such content
 - Bharatiya Nyaya Sanhita 2023 provisions on sexual harassment and voyeurism

Evidence reference : {evidence['evidence_id']}
SHA-256            : {evidence['sha256']}
Perceptual hash    : {evidence['perceptual_hashes']['phash']}
Collected (UTC)    : {evidence['collected_at_utc']}
Detector risk      : {evidence['detection']['risk_level']} ({evidence['detection']['risk_score']})

I request that you (1) remove the content immediately, (2) preserve logs for law
enforcement, (3) block re-uploads using the hashes above, and (4) confirm in writing.

Contact: {contact}
"""


# ----------------------------------------------------------------------
# STEP 5: VICTIM SUPPORT TRIAGE
# ----------------------------------------------------------------------
RESOURCES = [
    ("Report cybercrime (India)", "https://cybercrime.gov.in  |  Helpline 1930"),
    ("Block re-uploads of intimate images", "https://stopncii.org (hash-based, image never leaves your device)"),
    ("Women's helpline", "181 / National Commission for Women: ncw.nic.in"),
    ("Mental health support", "Tele-MANAS 14416 (free, 24x7)"),
    ("Immediate danger", "Dial 112"),
]


def triage(answers: dict) -> dict:
    pts = 0
    pts += 3 if answers.get("sexual_content") else 0
    pts += 3 if answers.get("threat_or_extortion") else 0
    pts += 2 if answers.get("spreading_fast") else 0
    pts += 2 if answers.get("know_perpetrator") else 0
    pts += 3 if answers.get("self_harm_thoughts") else 0
    pts += 1 if answers.get("minor_involved") else 0
    level = "CRITICAL" if pts >= 8 or answers.get("self_harm_thoughts") or answers.get("minor_involved") \
        else "HIGH" if pts >= 5 else "MODERATE"
    steps = ["Do NOT delete messages or pay/negotiate with extortionists; take screenshots with URLs and timestamps.",
             "Upload the image here to create a hashed evidence package.",
             "File a complaint at cybercrime.gov.in and send takedown notices.",
             "Tell one trusted person; you do not have to handle this alone."]
    if answers.get("self_harm_thoughts"):
        steps.insert(0, "Your safety comes first: call Tele-MANAS 14416 or 112 now, or reach out to someone near you.")
    if answers.get("minor_involved"):
        steps.insert(0, "A minor is involved: report immediately at cybercrime.gov.in (POCSO applies) and call 1098 (Childline).")
    if answers.get("threat_or_extortion"):
        steps.append("Extortion: report to 1930 immediately; do not send money.")
    return {"level": level, "score": pts, "steps": steps, "resources": RESOURCES}


# ----------------------------------------------------------------------
# STEP 6: CASE DATABASE
# ----------------------------------------------------------------------
def _db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS cases(
        case_id TEXT PRIMARY KEY, created TEXT, platform TEXT, url TEXT,
        risk_level TEXT, triage_level TEXT, status TEXT, evidence_json TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS registry(
        case_id TEXT, phash TEXT, dhash TEXT, added TEXT)""")
    return con


def create_case(platform, url, evidence, triage_level="N/A", add_to_registry=True) -> str:
    cid = "SF-" + uuid.uuid4().hex[:8].upper()
    con = _db()
    con.execute("INSERT INTO cases VALUES(?,?,?,?,?,?,?,?)",
                (cid, dt.datetime.utcnow().isoformat(), platform, url,
                 evidence["detection"]["risk_level"], triage_level, "Reported",
                 json.dumps(evidence, default=str)))
    if add_to_registry:
        h = evidence["perceptual_hashes"]
        con.execute("INSERT INTO registry VALUES(?,?,?,?)",
                    (cid, h["phash"], h["dhash"], dt.datetime.utcnow().isoformat()))
    con.commit()
    return cid


def list_cases():
    return _db().execute(
        "SELECT case_id, created, platform, url, risk_level, triage_level, status FROM cases ORDER BY created DESC"
    ).fetchall()


def update_status(case_id: str, status: str):
    con = _db(); con.execute("UPDATE cases SET status=? WHERE case_id=?", (status, case_id)); con.commit()


if __name__ == "__main__":  # quick CLI test:  python core.py image.jpg
    import sys
    data = open("pic.jpg", "rb").read()
    im = Image.open(io.BytesIO(data))
    d = detect(im)
    ev = build_evidence(data, im, d, "http://example.com/x", "Demo")
    print(json.dumps(ev, indent=2, default=str))
    print("Registry matches:", match_registry(im))