"""Train and evaluate classifiers on REAL photo crops produced by ``real-prepare``.

Two tasks, each its own classifier:
    lid   : ok | absent | defective          label : present | absent
Backends:
    hog   : HOG + colour histogram -> logistic regression (scikit-learn). Fast baseline, works everywhere.
    torch : fine-tuning of an ImageNet-pretrained ResNet18 (needs torch + torchvision, downloads weights once).
            NOT executed in the environment where this project was prepared - see README.

Honest reporting: every report shows the accuracy of the lazy "always answer the most common class" strategy,
a confusion matrix, per-class metrics and a per-dataset breakdown (to expose shortcuts such as 'this dataset
simply looks different from that one').
"""
from __future__ import annotations

import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import plots
from .real_prepare import imread

TASKS = {"lid": ["ok", "absent", "defective"], "label": ["present", "absent"]}
NEGATIVE = {"lid": "ok", "label": "present"}          # "no defect" class of each task


# ----------------------------------------------------------------------------- data access
def read_manifest(out_dir: Path) -> list[dict]:
    p = Path(out_dir) / "manifest.csv"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found - run 'python main.py real-prepare --src <datasets folder>' first")
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select_rows(rows, task, split, sources=None, include_whole=False):
    out = [r for r in rows if r["task"] == task and r["split"] == split]
    if sources:
        out = [r for r in out if r["dataset"] in sources]
    if not include_whole:
        out = [r for r in out if r["source_type"] != "whole"]
    return out


def load_images(rows, out_dir: Path):
    imgs, keep = [], []
    for r in rows:
        im = imread(Path(out_dir) / r["crop_path"])
        if im is not None:
            imgs.append(im)
            keep.append(r)
    return imgs, keep


# ----------------------------------------------------------------------------- features
_HOG = None


def hog_features(img_bgr: np.ndarray) -> np.ndarray:
    global _HOG
    if _HOG is None:
        _HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    im = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    h = _HOG.compute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).ravel()
    hist = cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([h, hist]).astype(np.float32)


# ----------------------------------------------------------------------------- backends
def macro_f1(y_true, y_pred, classes) -> float:
    f = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


class HogLogReg:
    backend = "hog"

    def __init__(self, classes, seed=0):
        self.classes, self.seed, self.model = list(classes), seed, None

    def _make(self, C):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))

    def fit(self, images, labels, val=None, **_):
        if len(set(labels)) < 2:
            raise ValueError("Training data contains a single class; need at least two (add datasets or use --include-whole).")
        X = np.stack([hog_features(i) for i in images])
        best, best_score = None, -1.0
        for C in ((0.02, 0.1, 0.5, 2.0) if val else (0.1,)):
            m = self._make(C).fit(X, labels)
            if not val:
                best = m
                break
            Xv = np.stack([hog_features(i) for i in val[0]])
            score = macro_f1(list(val[1]), list(m.predict(Xv)), self.classes)
            if score > best_score:
                best, best_score = m, score
        self.model = best
        return self

    def predict_proba(self, images) -> np.ndarray:
        P = self.model.predict_proba(np.stack([hog_features(i) for i in images]))
        out = np.zeros((len(images), len(self.classes)))
        for j, c in enumerate(self.model.classes_):
            out[:, self.classes.index(c)] = P[:, j]
        return out

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"backend": "hog", "classes": self.classes, "seed": self.seed, "model": self.model}, f)

    @classmethod
    def load(cls, path: Path):
        with open(path, "rb") as f:   # pickle: only load model files you created yourself
            d = pickle.load(f)
        o = cls(d["classes"], d["seed"])
        o.model = d["model"]
        return o


class TorchResNet:
    backend = "torch"
    _MEAN, _STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, classes, seed=0, epochs=8, lr=3e-4, batch=32, size=128):
        self.classes, self.seed, self.epochs, self.lr, self.batch, self.size = list(classes), seed, epochs, lr, batch, size
        self.net = None

    def _prep(self, im, augment=False, rng=None):
        im = cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if augment:
            if rng.random() < 0.5:
                im = im[:, ::-1]
            a, b = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
            im = np.clip(im.astype(np.float32) * a + b, 0, 255)
            M = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.08))
            im = cv2.warpAffine(np.ascontiguousarray(im), M, (self.size, self.size), borderMode=cv2.BORDER_REFLECT)
        x = (cv2.cvtColor(np.ascontiguousarray(im).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - self._MEAN) / self._STD
        return x.transpose(2, 0, 1)

    def _build(self, pretrained: bool):
        import torch
        import torchvision
        w = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        net = torchvision.models.resnet18(weights=w)
        net.fc = torch.nn.Linear(net.fc.in_features, len(self.classes))
        return net

    def fit(self, images, labels, val=None, **_):
        import torch
        if len(set(labels)) < 2:
            raise ValueError("Training data contains a single class; need at least two.")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = self._build(pretrained=True).to(dev)
        y = np.array([self.classes.index(l) for l in labels])
        counts = np.bincount(y, minlength=len(self.classes)).astype(np.float32)
        weights = torch.tensor(np.where(counts > 0, counts.sum() / (len(self.classes) * np.maximum(counts, 1)), 0.0), dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(images))
            tot = 0.0
            for s in range(0, len(perm), self.batch):
                idx = perm[s:s + self.batch]
                if len(idx) < 2:
                    continue
                xb = torch.tensor(np.stack([self._prep(images[i], True, rng) for i in idx]), device=dev)
                yb = torch.tensor(y[idx], device=dev)
                loss = loss_fn(self.net(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            print(f"  epoch {ep + 1}/{self.epochs}  train loss {tot / max(len(perm), 1):.4f}")
        self.net.eval()
        return self

    def predict_proba(self, images) -> np.ndarray:
        import torch
        dev = next(self.net.parameters()).device
        out = []
        with torch.no_grad():
            for s in range(0, len(images), 64):
                xb = torch.tensor(np.stack([self._prep(i) for i in images[s:s + 64]]), device=dev)
                out.append(torch.softmax(self.net(xb), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)))

    def save(self, path: Path):
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backend": "torch", "classes": self.classes, "seed": self.seed, "size": self.size, "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: Path):
        import torch
        d = torch.load(path, map_location="cpu")
        o = cls(d["classes"], d["seed"], size=d["size"])
        o.net = o._build(pretrained=False)
        o.net.load_state_dict(d["state"])
        o.net.eval()
        return o


def make_classifier(backend: str, task: str, seed: int = 0, epochs: int = 8):
    if backend == "hog":
        return HogLogReg(TASKS[task], seed)
    if backend == "torch":
        return TorchResNet(TASKS[task], seed, epochs=epochs)
    raise ValueError(f"Unknown backend '{backend}' (use 'hog' or 'torch')")


def load_classifier(path: Path):
    return HogLogReg.load(path) if Path(path).suffix == ".pkl" else TorchResNet.load(path)


def model_path(out_dir: Path, task: str, backend: str) -> Path:
    return Path(out_dir) / "models" / f"real_{task}.{'pkl' if backend == 'hog' else 'pt'}"


def find_model(out_dir: Path, task: str):
    for ext in ("pkl", "pt"):
        p = Path(out_dir) / "models" / f"real_{task}.{ext}"
        if p.is_file():
            return p
    return None


# ----------------------------------------------------------------------------- evaluation
def evaluate_task(task: str, classes, y_true, y_pred, datasets) -> dict:
    n = len(y_true)
    neg = NEGATIVE[task]
    cm = [[sum(t == a and p == b for t, p in zip(y_true, y_pred)) for b in classes] for a in classes]
    per_class = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        per_class.append({"class": c, "support": tp + fn, "precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None})
    tp = sum(t != neg and p != neg for t, p in zip(y_true, y_pred))
    tn = sum(t == neg and p == neg for t, p in zip(y_true, y_pred))
    fp = sum(t == neg and p != neg for t, p in zip(y_true, y_pred))
    fn = sum(t != neg and p == neg for t, p in zip(y_true, y_pred))
    div = lambda a, b: a / b if b else None
    per_ds = defaultdict(lambda: [0, 0])
    for t, p, d in zip(y_true, y_pred, datasets):
        per_ds[d][0] += t == p
        per_ds[d][1] += 1
    cnt = Counter(y_true)
    return {"task": task, "n": n, "classes": list(classes),
            "accuracy": div(sum(t == p for t, p in zip(y_true, y_pred)), n),
            "majority_baseline": div(max(cnt.values()), n) if cnt else None,
            "majority_class": cnt.most_common(1)[0][0] if cnt else None,
            "macro_f1": macro_f1(y_true, y_pred, classes), "per_class": per_class, "confusion": cm,
            "binary": {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
                       "false_accept_rate": div(fn, tp + fn), "false_reject_rate": div(fp, fp + tn)},
            "per_dataset": {d: {"accuracy": a / m, "n": m} for d, (a, m) in per_ds.items()}}


_T = {
    "ru": {"head": "Задача '{task}' ({desc}), выборка '{split}', образцов: {n}",
           "desc": {"lid": "состояние крышки", "label": "наличие этикетки"},
           "acc": "accuracy={acc}   macro-F1={mf}   | если всегда отвечать '{mc}': accuracy={base}",
           "cols": ["класс", "precision", "recall", "F1", "образцов"],
           "cm": "Матрица ошибок (строки = истина, столбцы = ответ модели):",
           "bin": "Как контроль «брак / не брак» (брак = не '{neg}'): precision={p}  recall={r}  пропущен брак (FAR)={far}  годное забраковано (FRR)={frr}",
           "ds": "По источникам данных:", "small": "ВНИМАНИЕ: меньше 30 образцов в одном из классов, выводы ненадёжны.",
           "lazy": "ВНИМАНИЕ: модель не лучше ответа «всегда {mc}» - обучение ничего не дало.",
           "legend": ["Как читать: accuracy обманчив при дисбалансе классов, поэтому рядом показан результат «ленивого» ответа.",
                      "  precision = из всего отнесённого к классу, сколько верно; recall = из всего реально принадлежащего классу, сколько найдено."]},
    "en": {"head": "Task '{task}' ({desc}), split '{split}', samples: {n}",
           "desc": {"lid": "lid state", "label": "label presence"},
           "acc": "accuracy={acc}   macro-F1={mf}   | lazy baseline, always '{mc}': accuracy={base}",
           "cols": ["class", "precision", "recall", "F1", "support"],
           "cm": "Confusion matrix (rows = truth, columns = model answer):",
           "bin": "As a defect / no-defect check (defect = not '{neg}'): precision={p}  recall={r}  missed defects (FAR)={far}  good rejected (FRR)={frr}",
           "ds": "Per data source:", "small": "WARNING: fewer than 30 samples in some class, conclusions are unreliable.",
           "lazy": "WARNING: the model is no better than always answering '{mc}' - training added nothing.",
           "legend": ["How to read: accuracy is misleading with imbalanced classes, so the lazy baseline is shown next to it.",
                      "  precision = of everything assigned to a class, how much is right; recall = of everything truly in a class, how much was found."]},
}


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def format_task_report(res: dict, split: str, lang: str = "ru", legend: bool = True) -> str:
    t = _T.get(lang, _T["en"])
    head = t["head"].format(task=res["task"], desc=t["desc"][res["task"]], split=split, n=res["n"])
    L = [head, "=" * len(head),
         t["acc"].format(acc=_f(res["accuracy"]), mf=_f(res["macro_f1"]), mc=res["majority_class"], base=_f(res["majority_baseline"]))]
    L.append("")
    L.append(f"{t['cols'][0]:<14}{t['cols'][1]:>11}{t['cols'][2]:>9}{t['cols'][3]:>8}{t['cols'][4]:>10}")
    for pc in res["per_class"]:
        L.append(f"{pc['class']:<14}{_f(pc['precision']):>11}{_f(pc['recall']):>9}{_f(pc['f1']):>8}{pc['support']:>10}")
    L.append("")
    L.append(t["cm"])
    L.append(f"{'':<14}" + "".join(f"{c:>11}" for c in res["classes"]))
    for c, row in zip(res["classes"], res["confusion"]):
        L.append(f"{c:<14}" + "".join(f"{v:>11}" for v in row))
    b = res["binary"]
    L.append("")
    L.append(t["bin"].format(neg=NEGATIVE[res["task"]], p=_f(b["precision"]), r=_f(b["recall"]), far=_f(b["false_accept_rate"]), frr=_f(b["false_reject_rate"])))
    if len(res["per_dataset"]) > 1:
        L.append(t["ds"] + "  " + "   ".join(f"{d}: {_f(v['accuracy'], 2)} (n={v['n']})" for d, v in sorted(res["per_dataset"].items())))
    if any(pc["support"] < 30 for pc in res["per_class"] if pc["support"] > 0):
        L.append(t["small"])
    if res["accuracy"] is not None and res["majority_baseline"] is not None and res["accuracy"] <= res["majority_baseline"] + 1e-9:
        L.append(t["lazy"].format(mc=res["majority_class"]))
    if legend:
        L.append("")
        L.extend(t["legend"])
    return "\n".join(L)


def _evaluate_split(clf, task, rows, out_dir):
    imgs, kept = load_images(rows, out_dir)
    if not imgs:
        return None
    P = clf.predict_proba(imgs)
    pred = [clf.classes[int(i)] for i in P.argmax(axis=1)]
    return evaluate_task(task, clf.classes, [r["label"] for r in kept], pred, [r["dataset"] for r in kept])


def train_real(out_dir: Path, backend: str = "hog", tasks=("lid", "label"), sources=None, include_whole=False,
               seed: int = 0, epochs: int = 8, lang: str = "ru", legend: bool = True) -> dict:
    out_dir = Path(out_dir)
    rows = read_manifest(out_dir)
    results = {}
    for task in tasks:
        tr = select_rows(rows, task, "train", sources, include_whole)
        va = select_rows(rows, task, "val", sources, include_whole)
        te = select_rows(rows, task, "test", sources, include_whole)
        cnt = Counter(r["label"] for r in tr)
        print(f"\n### Task '{task}': train={len(tr)} {dict(cnt)}  val={len(va)}  test={len(te)}")
        if len(cnt) < 2:
            print(f"    skipped: need at least two classes in the training split (found {dict(cnt)}). "
                  f"Add datasets that cover this task (see README) or pass --include-whole.")
            results[task] = {"skipped": True, "train_counts": dict(cnt)}
            continue
        imgs, kept = load_images(tr, out_dir)
        vimgs, vkept = load_images(va, out_dir)
        clf = make_classifier(backend, task, seed, epochs)
        clf.fit(imgs, [r["label"] for r in kept], val=(vimgs, [r["label"] for r in vkept]) if vimgs else None)
        path = model_path(out_dir, task, backend)
        clf.save(path)
        results[task] = {"model": str(path)}
        for split, rs in (("val", va), ("test", te)):
            res = _evaluate_split(clf, task, rs, out_dir)
            if res is None:
                print(f"\n(no '{split}' samples for task '{task}')")
                continue
            results[task][split] = res
            print("\n" + format_task_report(res, split, lang, legend and split == "test"))
            plots.plot_real_task(res, split, out_dir / f"real_{task}_{split}.png")
    with open(out_dir / "real_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=float)
    return results


def eval_real_models(out_dir: Path, split: str = "test", tasks=("lid", "label"), sources=None, include_whole=False,
                     lang: str = "ru", legend: bool = True) -> dict:
    out_dir = Path(out_dir)
    rows = read_manifest(out_dir)
    results = {}
    for task in tasks:
        mp = find_model(out_dir, task)
        if mp is None:
            print(f"\n(no trained model for task '{task}' - run real-train)")
            continue
        clf = load_classifier(mp)
        res = _evaluate_split(clf, task, select_rows(rows, task, split, sources, include_whole), out_dir)
        if res is None:
            print(f"\n(no '{split}' samples for task '{task}')")
            continue
        results[task] = res
        print("\n" + format_task_report(res, split, lang, legend))
        plots.plot_real_task(res, split, out_dir / f"real_{task}_{split}.png")
    return results


def predict_image(out_dir: Path, img_bgr: np.ndarray, box=None, margin: dict | None = None) -> dict:
    """Classify one photo. `box` = (x, y, w, h) in pixels of the cap / label region, or None for the whole image."""
    out = {}
    for task in TASKS:
        mp = find_model(out_dir, task)
        if mp is None:
            continue
        im = img_bgr
        if box is not None:
            x, y, w, h = box
            m = (margin or {}).get(task, 0.1)
            x0, y0 = max(0, int(x - w * m)), max(0, int(y - h * m))
            x1, y1 = min(img_bgr.shape[1], int(x + w * (1 + m))), min(img_bgr.shape[0], int(y + h * (1 + m)))
            im = img_bgr[y0:y1, x0:x1]
        clf = load_classifier(mp)
        p = clf.predict_proba([im])[0]
        out[task] = {c: float(v) for c, v in zip(clf.classes, p)}
    return out
