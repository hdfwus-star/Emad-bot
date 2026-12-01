"""
تدريب عماد بوت — يتعلم من صفقات الباك تست وش الظروف اللي تربح فيها الإشارة.

القاعدة الذهبية (عشان ما "يحفظ" الماضي):
  - يتدرب على الأيام القديمة (أول 70%)
  - يُختبر على آخر 30% من الأيام — أيام ما شافها أبد
  - ما ينحفظ النموذج إلا إذا حسّن النتيجة على الأيام الجديدة فعلاً

المخرجات:
  ml_report.md         التقرير بالعربي
  strategy_choice.json أفضل نسخة من الاستراتيجية (البوت يستخدمها تلقائياً)
  model.joblib         النموذج — بس إذا نجح في الاختبار
"""
import json
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest_real import VARIANT_PARAMS

NAMES = {
    "f_setup_orb": "نوع الإعداد", "f_minute": "وقت الدخول", "f_vwap_dist": "البعد عن VWAP",
    "f_orb_width": "عرض نطاق الافتتاح", "f_risk_pct": "مسافة الوقف", "f_reward_risk": "الهدف ÷ المخاطرة",
    "f_atr_pct": "سرعة السهم (ATR)", "f_day_change": "صعود اليوم لين الدخول",
    "f_last_bar_vol_ratio": "حجم آخر شمعة", "f_last_bar_body": "جسم آخر شمعة", "f_high_dist": "البعد عن قمة اليوم",
    "f_gap": "الفجوة", "f_rvol": "الحجم النسبي", "f_spy_change": "اتجاه السوق (SPY)", "f_log_shares": "عدد الأسهم",
}
MIN_TEST_KEPT = 30
MIN_AUC = 0.55  # أقل من كذا = النموذج ما يفرّق بين الرابح والخاسر (0.5 = عشوائي)


def models():
    return {
        "انحدار لوجستي": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "أشجار متعززة": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                  subsample=0.8, random_state=0),
    }


def pick_threshold(y_r, p):
    """يختار حد الاحتمال اللي يعطي أعلى متوسط R ويخلي 30% من الصفقات على الأقل — من بيانات التدريب بس."""
    best_t, best = 0.5, -9
    for t in np.arange(0.30, 0.71, 0.025):
        keep = p >= t
        if keep.mean() < 0.3 or keep.sum() < 10:
            continue
        m = y_r[keep].mean()
        if m > best:
            best_t, best = t, m
    return float(best_t)


def evaluate(df: pd.DataFrame, feats: list):
    days = np.sort(df["date"].unique())
    cut = days[int(len(days) * 0.7)]
    tr, te = df[df["date"] < cut], df[df["date"] >= cut]
    out = {"train_n": len(tr), "test_n": len(te), "cut": str(cut),
           "base_test": te["R"].mean() if len(te) else np.nan, "models": {}}
    if len(tr) < 60 or len(te) < 25:
        return out
    Xtr, ytr, Xte = tr[feats].values, (tr["R"] > 0).astype(int).values, te[feats].values
    for name, m in models().items():
        oof = np.full(len(tr), np.nan)  # احتمالات "خارج العينة" داخل التدريب لاختيار الحد
        for a, b in TimeSeriesSplit(n_splits=4).split(Xtr):
            if len(set(ytr[a])) < 2:
                continue
            mm = models()[name].fit(Xtr[a], ytr[a])
            oof[b] = mm.predict_proba(Xtr[b])[:, 1]
        ok = ~np.isnan(oof)
        thr = pick_threshold(tr["R"].values[ok], oof[ok]) if ok.sum() > 30 else 0.5
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        keep = p >= thr
        out["models"][name] = {
            "threshold": thr, "kept": int(keep.sum()),
            "test_avg": float(te["R"].values[keep].mean()) if keep.any() else np.nan,
            "test_win": float((te["R"].values[keep] > 0).mean()) if keep.any() else np.nan,
            "auc": float(roc_auc_score((te["R"] > 0).astype(int), p)) if te["R"].gt(0).nunique() > 1 else np.nan,
        }
    return out


def run(path="ml_dataset.csv"):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    feats = [c for c in df.columns if c.startswith("f_") and c != "f_news"]
    df = df.dropna(subset=feats + ["R"])
    halal_note = "كل الأسهم"
    if "halal" in df.columns:
        h = df[df["halal"] == True]
        if len(h) >= 300:  # البوت الحي ما يتداول إلا الحلال — فنتدرب ونختار عليها
            df, halal_note = h, "الأسهم المتوافقة شرعاً فقط"
    L = [f"# تقرير التدريب — {datetime.now():%Y-%m-%d}", "",
         f"صفقات للتدريب: **{len(df)}** ({halal_note}) · خصائص: {len(feats)}", "",
         "التدريب على أول 70% من الأيام، والاختبار على آخر 30% (أيام ما شافها النموذج).", "",
         "| النسخة | صفقات الاختبار | متوسط بدون فلتر | النموذج | صفقات بعد الفلتر | نسبة الربح | متوسط بعد الفلتر | AUC |",
         "|---|---|---|---|---|---|---|---|"]
    best = None  # (score, variant, model_name, info)
    base_best = None
    for variant, g in df.groupby("variant"):
        ev = evaluate(g.sort_values("date"), feats)
        bt = ev["base_test"]
        enough = len(g) >= 150 and ev["test_n"] >= 40 and variant in VARIANT_PARAMS  # ما نختار نسخة على كم صفقة محظوظة
        if enough and not np.isnan(bt) and (base_best is None or bt > base_best[0]):
            base_best = (bt, variant)
        if not ev["models"]:
            L.append(f"| {variant} | {ev['test_n']} | {bt:+.2f}R | — بيانات قليلة | | | | |")
            continue
        for mname, r in ev["models"].items():
            L.append(f"| {variant} | {ev['test_n']} | {bt:+.2f}R | {mname} | {r['kept']} | "
                     f"{r['test_win']:.0%} | {r['test_avg']:+.2f}R | {r['auc']:.2f} |")
            good = (r["kept"] >= MIN_TEST_KEPT and r["test_avg"] > 0.05 and r["test_avg"] > bt + 0.1
                    and r["auc"] >= MIN_AUC and variant in VARIANT_PARAMS)
            if good and (best is None or r["test_avg"] > best[0]):
                best = (r["test_avg"], variant, mname, r)
    L.append("")

    # أفضل نسخة بدون ذكاء اصطناعي — البوت يمشي عليها دائماً
    choice = {"variant": base_best[1] if base_best else "سرحان الأصلي",
              "params": VARIANT_PARAMS.get(base_best[1] if base_best else "سرحان الأصلي", {}),
              "base_test_avg": None if not base_best or np.isnan(base_best[0]) else round(float(base_best[0]), 3)}

    if best:
        _, variant, mname, r = best
        g = df[df["variant"] == variant]
        m = models()[mname].fit(g[feats].values, (g["R"] > 0).astype(int).values)
        joblib.dump({"model": m, "features": feats, "threshold": r["threshold"], "variant": variant,
                     "params": VARIANT_PARAMS.get(variant, {}), "trained": str(datetime.now().date()),
                     "test_avg": r["test_avg"], "kept": r["kept"]}, "model.joblib")
        choice.update({"variant": variant, "params": VARIANT_PARAMS.get(variant, {}), "ml": True})
        L += ["## ✅ النموذج نجح", "",
              f"- النسخة: **{variant}** · النموذج: **{mname}** · حد الاحتمال: {r['threshold']:.2f}",
              f"- على أيام ما شافها: {r['kept']} صفقة، نسبة ربح {r['test_win']:.0%}، متوسط **{r['test_avg']:+.2f}R**",
              "- انحفظ في model.joblib — البوت بيدخل بس الصفقات اللي النموذج يتوقع لها ربح.", ""]
        if mname == "أشجار متعززة":
            imp = sorted(zip(feats, m.feature_importances_), key=lambda x: -x[1])[:6]
            L += ["**أهم الأشياء اللي يعتمد عليها:**", ""] + [f"- {NAMES.get(k, k)}: {v:.0%}" for k, v in imp] + [""]
    else:
        L += ["## ❌ النموذج ما نجح", "",
              "ما فيه نموذج حسّن النتيجة بشكل واضح على الأيام اللي ما شافها — فما حفظته (حفظه كان بيضرّك).",
              f"البوت بيمشي على أفضل نسخة بدون ذكاء اصطناعي: **{choice['variant']}**.", ""]
        import os
        if os.path.exists("model.joblib"):
            os.remove("model.joblib")
    if base_best is None and not best:
        L += ["⚠️ ما فيه نسخة عندها صفقات كافية للحكم — خليت اختيار البوت الحالي زي ما هو.", ""]
    else:
        json.dump(choice, open("strategy_choice.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("ml_report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "ml_dataset.csv")
