"""SOUS-TITRES D'ORIGINE incrustés dans l'image : repérés puis FLOUTÉS (30/12/2026) — deux langues à l'écran, c'est illisible.

Même fichier dans Translate-video- (scripts/) et OSINT-teleprompter- (src/). Gratuit, tout en local (détecteur de texte
PP-OCR : toutes les écritures ; il trouve OÙ il y a du texte, il ne le lit pas).

Un sous-titre = un texte qui CHANGE sans arrêt, toujours à la même hauteur. Restent donc intacts : titre fixe, logo, @compte,
document montré à l'écran, panneau dans le décor. Jamais bloquant : au moindre souci, la vidéo passe telle quelle.
    m = preparer(video, dur, dossier, args_entree)   → {"masque", "w", "h", "ha"} ou None (rien à cacher)
    filtre(m, "[0:v]", "[p]")                        → morceau de filter_complex ffmpeg
Le flou suit chaque sous-titre (sa largeur, son début, sa fin) : quand il n'y en a pas à l'écran, l'image est intacte."""
from __future__ import annotations

import subprocess
from pathlib import Path

LARG, LARG_MIN = 704, 448      # analyse : largeur d'une vidéo horizontale, verticale
FIXE_S = 7.0        # même texte au même endroit plus longtemps : ce n'est pas un sous-titre


def _detecteur():
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(det_limit_side_len=LARG_MIN, det_limit_type="min")    # 3 fois plus rapide que le réglage d'origine

    def f(img):
        r = ocr(img, use_det=True, use_cls=False, use_rec=False)
        b = r[0] if isinstance(r, tuple) else r
        out = []
        for q in (b if b is not None else []):
            if len(q) != 4 and len(q):                     # selon la version : [quadrilatère, texte, score]
                q = q[0]
            q = np.asarray(q, dtype="float32").reshape(-1, 2)
            xs, ys = q[:, 0].tolist(), q[:, 1].tolist()
            out.append((min(xs), min(ys), max(xs), max(ys)))
        return out
    return f


def _images(video, w, h, fps, args, dur):
    import numpy as np
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", *(args or ["-i", str(video)]), "-an", "-t", f"{dur:.3f}", "-vf",
                          f"fps={fps},scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    n = w * h * 3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def _signature(img, b):
    """Petite empreinte du dessin des lettres (contours) : dit si c'est le MÊME texte d'une image à l'autre."""
    import cv2
    x0, y0, x1, y1 = (int(max(0, v)) for v in b)
    g = cv2.cvtColor(img[y0:max(y0 + 2, y1), x0:max(x0 + 2, x1)], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (48, 12), interpolation=cv2.INTER_AREA).astype("float32")
    g -= g.mean()
    return g / (float((g * g).sum()) ** 0.5 + 1e-6)


def _iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def _pistes(images, det, fps):
    """Suites d'images où le même texte reste au même endroit : [{"b": boîte, "k0", "k1", "bs": [(k, boîte)]}]."""
    vivantes, finies, n = [], [], 0
    for k, img in enumerate(images):
        n = k + 1
        boites = [(b, _signature(img, b)) for b in det(img) if b[2] - b[0] > 14 and b[3] - b[1] > 7]
        for b, s in boites:
            m = next((p for p in vivantes if p["k1"] >= k - 2 and p["k1"] < k and _iou(p["b"], b) > 0.72
                      and float((p["s"] * s).sum()) > 0.72), None)
            if m:
                m.update(k1=k, s=s)
                m["bs"].append((k, b))
            else:
                vivantes.append({"b": b, "s": s, "k0": k, "k1": k, "bs": [(k, b)]})
        finies += [p for p in vivantes if p["k1"] < k - 2]
        vivantes = [p for p in vivantes if p["k1"] >= k - 2]
    return finies + vivantes, n


def _bandes(pistes, n, fps, w, h):
    """Hauteurs où des textes COURTS se succèdent pendant une bonne partie de la vidéo."""
    from statistics import median

    def ecart(v):                                          # écart typique au milieu (un intrus ne compte pas)
        m = median(v)
        return median([abs(x - m) for x in v])
    # texte fixe : une longue présence au même endroit, même vue en plusieurs morceaux (détection qui clignote)
    seuil, fixes = min(FIXE_S, max(3.0, n / fps * 0.45)), []
    for p in pistes:
        # même texte, même place, à peine interrompu : une seule présence (un @compte que le détecteur perd une image sur trois)
        meme = sorted((q["k0"], q["k1"]) for q in pistes if q is p or (_iou(q["b"], p["b"]) > 0.7 and float((q["s"] * p["s"]).sum()) > 0.8))
        i = j = meme.index((p["k0"], p["k1"]))
        while i and meme[i][0] - meme[i - 1][1] <= 2 * fps:
            i -= 1
        while j + 1 < len(meme) and meme[j + 1][0] - meme[j][1] <= 2 * fps:
            j += 1
        if sum(y - x + 1 for x, y in meme[i:j + 1]) / fps >= seuil * (1 if i == j else 0.8):
            fixes.append(p["b"])
            p["fixe"] = True
    courts = [p for p in pistes if not p.get("fixe") and not any(_iou(p["b"], f) > 0.5 for f in fixes)
              and (p["k1"] - p["k0"] + 1) / fps < FIXE_S
              # une LIGNE de texte : plus large que haute, pas géante (barbe, tableau, main = fausses lettres)
              and p["b"][2] - p["b"][0] > 1.7 * (p["b"][3] - p["b"][1]) and p["b"][3] - p["b"][1] < 0.095 * h]
    out, reste = [], courts
    for _ in range(2):                                     # au plus 2 hauteurs (sous-titres qui passent du bas au haut)
        best = None
        for c in reste:
            cy, ch = (c["b"][1] + c["b"][3]) / 2, c["b"][3] - c["b"][1]
            g = [p for p in reste if abs((p["b"][1] + p["b"][3]) / 2 - cy) < ch * 1.7 and 0.55 < (p["b"][3] - p["b"][1]) / ch < 1.8]
            vus = {k for p in g for k, _ in p["bs"]}
            if best is None or len(vus) > len(best[1]):
                best = (g, vus)
        if not best:
            break
        g, vus = best
        # changements de texte = instants où une piste commence ; un vrai sous-titre change au moins toutes les ~6 s de présence
        debuts = sorted({p["k0"] for p in g})
        chang = sum(1 for a, b in zip([-9] + debuts, debuts) if b - a >= 1)
        cx = [(p["b"][0] + p["b"][2]) / 2 / w for p in g]
        gx = [p["b"][0] / w for p in g]
        dx = [p["b"][2] / w for p in g]
        aligne = min(ecart(cx), ecart(gx), ecart(dx)) if len(g) > 1 else 1
        # combien d'autres lignes de texte en même temps ? (document, page web, écran d'ordinateur : pas des sous-titres)
        autres = median([sum(1 for p in courts if p["k0"] <= k <= p["k1"]) for k in vus]) if vus else 0
        larges = sum(1 for p in g if p["b"][2] - p["b"][0] > 0.18 * w) / max(1, len(g))
        ok = (len(vus) / n >= 0.18 and chang >= max(4, len(vus) / fps / 6) and aligne < 0.09 and autres <= 5 and larges >= 0.35)
        if ok:
            out.append(g)
        ids = {id(p) for p in g}
        reste = [p for p in reste if id(p) not in ids]
        if not ok and len(vus) / n < 0.18:
            break
    return out


def preparer(video, dur: float, dossier, args_entree=None, log=print) -> dict | None:
    try:
        import cv2  # noqa: F401
        det = _detecteur()
    except Exception as e:  # noqa: BLE001
        log(f"Sous-titres d'origine : détecteur absent ({str(e)[:80]}) → vidéo laissée telle quelle")
        return None
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:stream_side_data=rotation", "-of", "default=nw=1", str(video)],
                           capture_output=True, text=True, timeout=60).stdout
        d = dict(x.split("=", 1) for x in r.split() if "=" in x)
        W, H = int(d["width"]), int(d["height"])
        if abs(int(float(d.get("rotation", 0)))) in (90, 270):
            W, H = H, W
        w = LARG if W >= H else LARG_MIN
        h = round(w * H / W / 2) * 2
        fps = 3 if dur <= 240 else 2 if dur <= 900 else 1
        pistes, n = _pistes(_images(video, w, h, fps, args_entree, dur), det, fps)
        if n < 6:
            return None
        import cv2
        import numpy as np
        cases = {}                                    # image → rectangles à flouter
        for g in _bandes(pistes, n, fps, w, h):
            hs = sorted(p["b"][3] - p["b"][1] for p in g)
            ha = hs[len(hs) // 2]
            ya, yb = min(p["b"][1] for p in g), max(p["b"][3] for p in g)
            if yb - ya > 0.3 * h:
                continue
            par_k = {}
            for p in pistes:                          # même les mots isolés (« Oui, ») de cette hauteur, jamais un texte fixe
                cy = (p["b"][1] + p["b"][3]) / 2
                if not (ya - 2 <= cy <= yb + 2) or p.get("fixe") or (p["k1"] - p["k0"] + 1) / fps >= FIXE_S or p["b"][3] - p["b"][1] > 1.9 * ha:
                    continue
                for k, b in p["bs"]:
                    par_k.setdefault(k, []).append(b)
                for k in range(p["k0"], p["k1"]):     # détection manquée au milieu : on garde le rectangle
                    par_k.setdefault(k, []).append(p["b"])
            for k, bs in par_k.items():
                b = (min(x[0] for x in bs) - 0.55 * ha, min(x[1] for x in bs) - 0.4 * ha,
                     max(x[2] for x in bs) + 0.55 * ha, max(x[3] for x in bs) + 0.4 * ha)
                for v in (k - 1, k, k + 1):           # il apparaît ou disparaît entre deux mesures : une de plus de chaque côté
                    cases.setdefault(v, []).append((b, ha))
            log(f"Sous-titres d'origine repérés à {100 * ya / h:.0f}–{100 * yb / h:.0f} % de la hauteur, à l'écran "
                f"{len(par_k) / fps:.0f} s sur {dur:.0f} s → floutés")
        if not cases:
            log("Sous-titres d'origine : aucun (titres fixes et logos laissés intacts)")
            return None
        out = str(Path(dossier) / "masque_soustitres.mkv")
        p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
                              "-i", "-", "-c:v", "ffv1", out], stdin=subprocess.PIPE)
        # masque avancé d'une demi-mesure : chaque image du masque vaut autour de l'instant mesuré
        for k in range(n + 3 * fps):
            m = np.zeros((h, w), np.uint8)
            for (x0, y0, x1, y1), ha in cases.get(k, []):
                cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
            if m.any():
                m = cv2.blur(m, (int(ha * 0.5) | 1, int(ha * 0.5) | 1))
            p.stdin.write(m.tobytes())
        p.stdin.close()
        if p.wait() or not Path(out).exists():
            raise RuntimeError("masque non écrit")
        has = [ha for v in cases.values() for _, ha in v]
        return {"masque": out, "w": W, "h": H, "ha": sorted(has)[len(has) // 2] * W / w}
    except Exception as e:  # noqa: BLE001 - confort : jamais bloquant
        log(f"Sous-titres d'origine : analyse impossible ({type(e).__name__} {str(e)[:100]}) → vidéo laissée telle quelle")
        return None


def filtre(m: dict, entree: str, sortie: str) -> str:
    """Flou fort (aucune lettre lisible), bords fondus, seulement là où le masque est blanc."""
    W, H = m["w"], m["h"]
    c = max(6.0, m["ha"] * 0.8)                       # taille d'un « carreau » de flou : presque la hauteur des lettres
    pw, ph = max(4, round(W / c)), max(4, round(H / c))
    f = str(m["masque"]).replace("\\", "/").replace(":", "\\:").replace("'", "")
    return (f"{entree}split=2[soa][sob];[sob]scale={pw}:{ph}:flags=area,scale={W}:{H}:flags=bicubic,format=yuv420p[sof];"
            f"movie='{f}',scale={W}:{H}:flags=bilinear,format=gray[som];[sof][som]alphamerge[soc];"
            f"[soa][soc]overlay=0:0:eof_action=pass,format=yuv420p{sortie}")
