"""Market-design analysis of BOSS bidder behaviour.

Run from the project root:
    .venv/bin/python -I <this file> [section ...]
Sections: panel b1 b2 b3 b4 b4x b5 b5x anchor b6 digits strat strat2 strat3   (default: all)

Dev terms only. Never touches the sealed term.
"""
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
from bossbid import io

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
KEY = ["term", "course", "section"]
RNG = np.random.default_rng(20261101)

R1W1, R1W2, R1AW1, R1AW2, R1AW3, R1BW1, R1BW2 = 11, 12, 21, 22, 23, 31, 32
R2W1, R2W2, R2W3, R2AW1, R2AW2, R2AW3 = 61, 62, 63, 71, 72, 73
REG_RANKS = [11, 12, 21, 22, 23, 31, 32, 61, 62, 63, 71, 72, 73]
WNAME = {11: "R1W1", 12: "R1W2", 21: "1AW1", 22: "1AW2", 23: "1AW3", 31: "1BW1", 32: "1BW2",
         61: "R2W1", 62: "R2W2", 63: "R2W3", 71: "2AW1", 72: "2AW2", 73: "2AW3"}
REFUND_CAP = {11: 50, 12: 50, 21: 50, 22: 50, 23: 50, 31: 40, 32: 40,
              61: 30, 62: 30, 63: 30, 71: 10, 72: 10, 73: 10}
TIER_ORDER = ["hot", "warm", "mild", "cold", "new"]


def header(text):
    print("\n" + "=" * 100 + f"\n{text}\n" + "=" * 100)


def show(frame, name=None, digits=3):
    if name:
        print(f"\n-- {name}")
    print(frame.round(digits).to_string())
    if name:
        safe = re.sub(r"[^A-Za-z0-9]+", "_", name)[:70]
        frame.to_csv(OUT / f"{safe}.csv")


def seat_bin(s):
    return pd.cut(s, [0, 1, 2, 4, 9, 19, 1000], labels=["1", "2", "3-4", "5-9", "10-19", "20+"])


def load_panel():
    """All windows, all regular terms, with seat-flow accounting.

    Seat flows, in chronological order within a term-course-section:
      quota   = opening_vacancy_t - opening_vacancy_{t-1}   (administrative release)
      drops   = enrolled_{t-1} - (opening_t - seats_t)       (net students leaving before this window's process)
      reappear= seats_t - after_{t-1} = drops + quota         (holds on 96.5% of rows)
    seats_open = after_{t-1} + max(quota, 0) is the best proxy for what the class
    search shows at window open: `seats` (Before Process) also holds in-window drops.
    """
    d = io.load_dev()
    d = d[d.regular_term].copy()
    d["term_seq"] = d["tidx"].astype(int)
    d = d.sort_values(KEY + ["window_rank"]).reset_index(drop=True)
    g = d.groupby(KEY, sort=False)
    d["prev_rank"] = g.window_rank.shift()
    d["prev_after"] = g.after_vacancy.shift()
    d["prev_enr"] = g.enrolled.shift()
    d["prev_open"] = g.opening_vacancy.shift()
    d["reappear"] = d.seats - d.prev_after
    d["quota"] = d.opening_vacancy - d.prev_open
    d["pre_enr"] = d.opening_vacancy - d.seats
    d["drops"] = d.prev_enr - d.pre_enr
    d["winners"] = d.seats - d.after_vacancy
    d["seats_open"] = (d.prev_after + d.quota.clip(lower=0)).clip(lower=0)
    d.loc[d.window_rank == R1W1, "seats_open"] = d.loc[d.window_rank == R1W1, "seats"]
    d["filled"] = d.had_bids & (d.after_vacancy <= 0) & (d.seats > 0)
    d["regular_session"] = d.session == "Regular Academic Session"
    d["pair"] = d.course + " | " + d.instructor.fillna("?")
    d["has_prof"] = d.instructor.notna()
    d["log_med"] = np.log(d.median_bid)
    d["log_min"] = np.log(d.min_bid)
    d["log_need"] = np.log(d.price_needed)
    return d


def r1w1_table(d):
    """One row per section-term: its Round 1 Window 1 outcome."""
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session].copy()
    r = r.rename(columns={"min_bid": "r1_min", "median_bid": "r1_med", "filled": "r1_filled",
                          "seats": "r1_seats", "after_vacancy": "r1_after", "had_bids": "r1_bids"})
    return r[KEY + ["r1_min", "r1_med", "r1_filled", "r1_seats", "r1_after", "r1_bids"]]


def history_table(d):
    """Pair-level R1W1 history from the most recent earlier same-type term.

    Returns one row per term-pair with hist_med (mean over the pair's sections
    in that earlier term), hist_min (filled sections only), hist_fill, and the
    tier a student could know before R1W1 opens.
    """
    r = d[(d.window_rank == R1W1) & d.in_model & d.has_prof].copy()
    agg = r.groupby(["term_seq", "t2", "pair"]).agg(
        p_med=("median_bid", lambda s: np.exp(np.log(s).mean())),
        p_min=("min_bid", lambda s: np.exp(np.log(s).mean())),
        p_fill=("filled", "mean"),
        p_n=("section", "size"),
    ).reset_index()
    filled = r[r.filled].groupby(["term_seq", "pair"]).min_bid.apply(lambda s: np.exp(np.log(s).mean())).rename("p_clear")
    agg = agg.merge(filled.reset_index(), on=["term_seq", "pair"], how="left")
    rows = []
    for term_seq in sorted(agg.term_seq.unique()):
        t2 = term_seq % 2
        past = agg[(agg.term_seq < term_seq) & (agg.t2 == t2)].sort_values("term_seq")
        last = past.groupby("pair").tail(1).copy()
        last["term_seq"] = term_seq
        rows.append(last.rename(columns={"p_med": "hist_med", "p_min": "hist_min", "p_fill": "hist_fill",
                                         "p_clear": "hist_clear", "p_n": "hist_n"}).drop(columns="t2"))
    return pd.concat(rows, ignore_index=True)


def add_tier(frame):
    """Tier known before R1W1 opens, from the pair's last same-type term."""
    med = frame.hist_med
    fill = frame.hist_fill
    tier = np.select(
        [med.isna(), (med >= 40), (med >= 25), (fill > 0)],
        ["new", "hot", "warm", "mild"],
        default="cold",
    )
    frame["tier"] = pd.Categorical(tier, TIER_ORDER, ordered=True)
    return frame


def section_num(s):
    m = re.fullmatch(r"G(\d+)", str(s))
    return int(m.group(1)) if m else np.nan


# ---------------------------------------------------------------------------
# Panel sanity
# ---------------------------------------------------------------------------
def s_panel(d):
    header("PANEL: seat-flow accounting")
    x = d[d.prev_after.notna()]
    print("identity reappear = drops + quota holds on", round((x.reappear == x.drops + x.quota).mean(), 4))
    t = x.groupby("window_rank").agg(
        rows=("seats", "size"),
        any_reappear=("reappear", lambda s: (s > 0).mean()),
        seats_from_drops=("drops", lambda s: s[s > 0].sum()),
        seats_from_quota=("quota", lambda s: s[s > 0].sum()),
    )
    show(t, "seat flows by window (all sections)")
    m = d[d.in_model & (d.window_rank > R1W1)]
    print("\nin-model later windows where seats != seats_open:", round((m.seats != m.seats_open).mean(), 3))
    print("in-model later windows where seats > seats_open:", round((m.seats > m.seats_open).mean(), 3))
    print("in-model later windows with seats_open == 0 but seats > 0:", round((m.seats_open == 0).mean(), 3))


# ---------------------------------------------------------------------------
# B1 prof popularity
# ---------------------------------------------------------------------------
def nested_adjr2(y, groups_list):
    """Adjusted R2 for nested group fixed effects, one level at a time."""
    sst = ((y - y.mean()) ** 2).sum()
    n = len(y)
    out = []
    for name, grp in groups_list:
        k = grp.nunique()
        fit = y.groupby(grp).transform("mean")
        sse = ((y - fit) ** 2).sum()
        r2 = 1 - sse / sst
        adj = 1 - (sse / (n - k)) / (sst / (n - 1)) if n > k else np.nan
        out.append((name, k, r2, adj))
    return pd.DataFrame(out, columns=["level", "groups", "r2", "adj_r2"]).set_index("level")


def s_b1(d):
    header("B1 PROF POPULARITY: variance decomposition")
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof].copy()
    r["tcp"] = r.term + "|" + r.pair
    r["cp"] = r.pair
    samples = {
        "median, all sections with bids": (r[r.had_bids], "log_med"),
        "min, filled sections only": (r[r.filled], "log_min"),
        "price needed, all sections (10 if not filled)": (r, "log_need"),
    }
    res = {}
    for name, (s, col) in samples.items():
        y = s[col] - s.groupby("term")[col].transform("mean") + s[col].mean()
        levels = [("course", s.course), ("course+prof", s.cp), ("course+prof+term", s.tcp)]
        t = nested_adjr2(y, levels)
        total_term = 1 - ((s[col] - s.groupby("term")[col].transform("mean")) ** 2).sum() / ((s[col] - s[col].mean()) ** 2).sum()
        adj = t.adj_r2
        res[name] = {
            "n": len(s),
            "term": total_term,
            "course": adj["course"],
            "prof_within_course": adj["course+prof"] - adj["course"],
            "prof_x_term": adj["course+prof+term"] - adj["course+prof"],
            "section_residual": 1 - adj["course+prof+term"],
            "sd_log_total": s[col].std(),
        }
    show(pd.DataFrame(res).T, "nested variance shares (adj-R2 increments, term demeaned first)")

    # Identification-friendly subsample: pair seen in 2+ terms, multi-section in at least one.
    s = r[r.had_bids].copy()
    nterms = s.groupby("pair").term.transform("nunique")
    multi = s.groupby("tcp").section.transform("size")
    s2 = s[(nterms >= 2) & (s.groupby("pair").section.transform("size") >= 3)]
    y = s2.log_med - s2.groupby("term").log_med.transform("mean") + s2.log_med.mean()
    t = nested_adjr2(y, [("course", s2.course), ("course+prof", s2.cp), ("course+prof+term", s2.tcp)])
    show(t, "same, median, pairs seen in 2+ terms with 3+ section-terms")
    print("multi-section share of R1W1 rows:", round((multi >= 2).mean(), 3))

    # Courses with 2+ profs in the same term: how much price sits between profs?
    s = r[r.had_bids].copy()
    cgp = s.groupby(["term", "course"]).instructor.transform("nunique")
    s3 = s[cgp >= 2].copy()
    y = s3.log_med - s3.groupby(["term", "course"]).log_med.transform("mean")
    between = s3.groupby(["term", "course", "instructor"]).log_med.transform("mean") - s3.groupby(["term", "course"]).log_med.transform("mean")
    print("\ncourse-term with 2+ profs: n rows", len(s3))
    print("  SD log med within course-term:", round(y.std(), 3), " SD of prof-mean part:", round(between.std(), 3),
          " share of variance between profs:", round(between.var() / y.var(), 3))
    gap = s3.groupby(["term", "course", "instructor"]).median_bid.mean().groupby(["term", "course"]).agg(lambda v: v.max() - v.min())
    print("  e$ gap dearest vs cheapest prof in same course-term (median of mean median bid):", round(gap.median(), 2),
          " p75:", round(gap.quantile(.75), 2), " p90:", round(gap.quantile(.9), 2))

    # Out-of-time: what predicts this term's section median?
    hist = history_table(d)
    res = []
    r0 = r[r.had_bids].merge(hist[["term_seq", "pair", "hist_med"]], on=["term_seq", "pair"], how="left")
    for t in sorted(r0.term_seq.unique()):
        if t < 2:
            continue
        past = r0[r0.term_seq < t]
        past_st = past[past.t2 == t % 2]
        course_mean = past_st.groupby("course").log_med.mean()
        cur = r0[r0.term_seq == t].copy()
        cur["p_course"] = cur.course.map(course_mean)
        cur["p_pair"] = np.log(cur.hist_med)
        ok = cur.dropna(subset=["p_course", "p_pair"])
        ev = ok.log_med
        res.append(dict(term=t, n=len(ok), r2_course=1 - ((ev - ok.p_course) ** 2).sum() / ((ev - ev.mean()) ** 2).sum(),
                        r2_pair=1 - ((ev - ok.p_pair) ** 2).sum() / ((ev - ev.mean()) ** 2).sum(),
                        mae_course=np.abs(np.exp(ok.p_course) - ok.median_bid).mean(),
                        mae_pair=np.abs(np.exp(ok.p_pair) - ok.median_bid).mean()))
    t = pd.DataFrame(res).set_index("term")
    show(t, "out-of-time R2 for section median: course history vs prof-in-course history")
    print("pooled mean:", t.mean().round(3).to_dict())


# ---------------------------------------------------------------------------
# B2 timing
# ---------------------------------------------------------------------------
def s_b2(d):
    header("B2 LESSON TIMING: within-prof spread and section-number proxy")
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof & d.had_bids].copy()
    r["snum"] = r.section.map(section_num)
    r = r[r.snum.notna()].copy()
    grp = ["term", "course", "instructor"]
    r["n_sib"] = r.groupby(grp).section.transform("size")
    m = r[r.n_sib >= 2].copy()
    m["dev"] = m.log_med - m.groupby(grp).log_med.transform("mean")
    m["pos"] = m.groupby(grp).snum.rank(method="first").astype(int)
    agg = m.groupby(grp).agg(n=("section", "size"), med_max=("median_bid", "max"), med_min=("median_bid", "min"),
                             med_gm=("log_med", lambda s: np.exp(s.mean())), n_filled=("filled", "sum"))
    agg["spread"] = agg.med_max - agg.med_min
    agg["ratio"] = agg.med_max / agg.med_min
    print("groups (term-course-prof with 2+ sections):", len(agg), " sections:", len(m))
    desc = agg.groupby(pd.cut(agg.med_gm, [0, 15, 25, 40, 1000], labels=["<15", "15-25", "25-40", "40+"]), observed=True).agg(
        groups=("n", "size"), spread_med=("spread", "median"), spread_p75=("spread", lambda s: s.quantile(.75)),
        spread_p90=("spread", lambda s: s.quantile(.9)), ratio_med=("ratio", "median"), ge5=("spread", lambda s: (s >= 5).mean()), ge10=("spread", lambda s: (s >= 10).mean()))
    show(desc, "within-prof same-term spread of R1W1 median bid, by price level")
    print("all groups: spread median", round(agg.spread.median(), 2), "p75", round(agg.spread.quantile(.75), 2), "ratio median", round(agg.ratio.median(), 3))

    # All sections filled: clearing-price spread
    f = r[r.filled & (r.n_sib >= 2)].copy()
    f["nf"] = f.groupby(grp).section.transform("size")
    f = f[f.nf >= 2]
    fa = f.groupby(grp).agg(mx=("min_bid", "max"), mn=("min_bid", "min"))
    fa["spread"] = fa.mx - fa.mn
    print("both-filled groups:", len(fa), " clearing-min spread median", round(fa.spread.median(), 2), "p75", round(fa.spread.quantile(.75), 2), "p90", round(fa.spread.quantile(.9), 2))

    # Share of section-level variance in deviation that is sampling noise (rough).
    n_bid = (m.seats - m.after_vacancy).clip(lower=1)
    sig = ((m.median_bid - m.min_bid) / 2).clip(lower=.5)
    noise_sd = 1.253 * sig / np.sqrt(n_bid) / m.median_bid
    print("dev SD (log):", round(m.dev.std(), 3), " rough sampling SD of log median:", round(float(np.sqrt((noise_sd ** 2).mean())), 3))

    # Persistence within term, R1W1 -> 1A W1 (same prof siblings)
    later = d[(d.window_rank == R1AW1) & d.in_model & d.had_bids][KEY + ["log_med", "log_min", "filled"]].rename(
        columns={"log_med": "lm2", "log_min": "ln2", "filled": "f2"})
    z = m.merge(later, on=KEY)
    z["cnt"] = z.groupby(grp).section.transform("size")
    z = z[z.cnt >= 2]
    z["dev0"] = z.log_med - z.groupby(grp).log_med.transform("mean")
    z["dev2"] = z.lm2 - z.groupby(grp).lm2.transform("mean")
    print("within-term persistence of sibling deviation R1W1->1AW1: corr", round(z.dev0.corr(z.dev2), 3), "n", len(z))

    # Persistence across terms for the same label
    m2 = m[["term_seq", "t2", "course", "instructor", "section", "dev", "n_sib", "snum"]].copy()
    res = []
    for lag, nm in [(2, "same type, 1 year"), (1, "adjacent term")]:
        a = m2.copy()
        a["term_seq"] = a.term_seq + lag
        j = m2.merge(a, on=["term_seq", "course", "instructor", "section"], suffixes=("", "_lag"))
        j = j[j.n_sib == j.n_sib_lag]
        rho = j.dev.corr(j.dev_lag)
        # permutation null: shuffle lagged dev inside group
        null = []
        for _ in range(200):
            perm = j.groupby(["term_seq", "course", "instructor"]).dev_lag.transform(lambda s: RNG.permutation(s.values))
            null.append(j.dev.corr(perm))
        two = j[j.n_sib == 2]
        same_dear = ((two.dev > 0) == (two.dev_lag > 0)).mean()
        res.append(dict(lag=nm, n=len(j), corr=rho, null_mean=np.mean(null), null_p95=np.quantile(null, .95), two_section_same_dearer=same_dear, n_two=len(two) // 2))
    show(pd.DataFrame(res).set_index("lag"), "persistence of a section label's premium across terms (same prof, same label)")

    # Position effect
    pos = m[m.n_sib.between(2, 4)].groupby(["n_sib", "pos"]).dev.agg(["mean", "std", "size"])
    pos["se"] = pos["std"] / np.sqrt(pos["size"])
    show(pos, "mean log deviation by section-number position within prof-term")

    # Adjacent label pairs only (G3,G4 back-to-back?) and odd/even
    m["odd"] = (m.snum % 2 == 1)
    print("odd vs even label mean dev:", m.groupby("odd").dev.mean().round(4).to_dict())
    c = r.copy()
    c["n_c"] = c.groupby(["term", "course"]).section.transform("size")
    c = c[c.n_c >= 4]
    c["dev_c"] = c.log_med - c.groupby(["term", "course", "instructor"]).log_med.transform("mean")
    c["order"] = c.groupby(["term", "course"]).snum.rank(pct=True)
    print("corr(course-order of label, within-prof dev), big courses:", round(c.dev_c.corr(c.order), 3), "n", len(c))

    # Value of knowing timing: oracle bound on R1W1 forecast error
    hist = history_table(d)
    h = r.merge(hist[["term_seq", "pair", "hist_med"]], on=["term_seq", "pair"], how="inner")
    h = h[h.term_seq >= 2].copy()
    h["e"] = h.log_med - np.log(h.hist_med)
    h["e_group"] = h.groupby(grp).e.transform("mean")
    h["e_dev"] = h.e - h.e_group
    h["n_sib"] = h.groupby(grp).section.transform("size")
    mult = h[h.n_sib >= 2]
    print("\nforecast-error decomposition on multi-section prof-terms, R1W1 median (n=%d):" % len(mult))
    print("  SD total error %.3f | SD prof-term common part %.3f | SD within-prof part %.3f | within share of var %.3f" % (
        mult.e.std(), mult.e_group.std(), mult.e_dev.std(), mult.e_dev.var() / mult.e.var()))
    print("  all sections: within-prof share of total forecast variance %.3f" % (mult.e_dev.var() * len(mult) / len(h) / h.e.var()))
    q80a = mult.e.quantile(.8)
    q80b = (mult.e - mult.e_dev).quantile(.8)
    gm = np.exp(np.log(mult.median_bid).mean())
    print("  q80 of error: no timing %.3f; perfect within-prof knowledge %.3f; saving at typical median e$%.1f: e$%.2f" % (q80a, q80b, gm, gm * (np.exp(q80a) - np.exp(q80b))))
    hot = mult[mult.hist_med >= 40]
    q80a = hot.e.quantile(.8)
    q80b = (hot.e - hot.e_dev).quantile(.8)
    gm = np.exp(np.log(hot.median_bid).mean())
    print("  hot sections n=%d: q80 %.3f -> %.3f, saving at e$%.1f: e$%.2f" % (len(hot), q80a, q80b, gm, gm * (np.exp(q80a) - np.exp(q80b))))

    # Refinements: comparable seat counts, filled pairs, significance of the position effect
    sz = m.copy()
    sz["seat_ratio"] = sz.groupby(grp).seats.transform("max") / sz.groupby(grp).seats.transform("min")
    same = sz[sz.seat_ratio <= 1.25]
    a2 = same.groupby(grp).agg(mx=("median_bid", "max"), mn=("median_bid", "min"), gm=("log_med", lambda s: np.exp(s.mean())), nf=("filled", "sum"), n=("section", "size"))
    a2["spread"] = a2.mx - a2.mn
    show(a2.groupby(pd.cut(a2.gm, [0, 15, 25, 40, 1000], labels=["<15", "15-25", "25-40", "40+"]), observed=True).agg(
        groups=("n", "size"), spread_med=("spread", "median"), spread_p75=("spread", lambda s: s.quantile(.75)), spread_p90=("spread", lambda s: s.quantile(.9))),
        "spread when sibling seat counts are within 25%")
    allf = a2[a2.nf == a2.n]
    print("comparable seats, all filled: groups", len(allf), "spread med", round(allf.spread.median(), 2), "p75", round(allf.spread.quantile(.75), 2), "p90", round(allf.spread.quantile(.9), 2))
    print("spread as % of price (comparable seats): med", round((a2.spread / a2.gm).median(), 3), "p90", round((a2.spread / a2.gm).quantile(.9), 3))
    two = m[m.n_sib == 2].copy()
    pos2 = two[two.pos == 2].set_index(grp)
    pos1 = two[two.pos == 1].set_index(grp)
    diff = (pos2.log_med - pos1.log_med).dropna()
    bt = diff.groupby(level="term").mean()
    print("two-section groups, later-label minus earlier-label log median: mean %.4f se %.4f share later dearer %.3f n %d" % (diff.mean(), diff.std() / np.sqrt(len(diff)), (diff > 0).mean(), len(diff)))
    print("  by term:", bt.round(3).to_dict())
    adj = two.groupby(grp).snum.agg(lambda s: s.max() - s.min())
    dj = diff.reset_index().merge(adj.rename("gapnum").reset_index(), on=grp)
    print("  adjacent labels only: mean %.4f n %d; non-adjacent: mean %.4f n %d" % (dj[dj.gapnum == 1].log_med.mean(), (dj.gapnum == 1).sum(), dj[dj.gapnum > 1].log_med.mean(), (dj.gapnum > 1).sum()))
    # e$ effect of the later label
    pe = (pos2.median_bid - pos1.median_bid).dropna()
    print("  e$ gap later minus earlier: mean %.2f median %.2f" % (pe.mean(), pe.median()))
    # clearing-based oracle on filled rows
    hist2 = history_table(d)
    hc = r[r.filled].merge(hist2[["term_seq", "pair", "hist_clear"]], on=["term_seq", "pair"], how="inner").dropna(subset=["hist_clear"])
    hc = hc[hc.term_seq >= 2].copy()
    hc["n_f"] = hc.groupby(grp).section.transform("size")
    hc = hc[hc.n_f >= 2].copy()
    hc["e"] = hc.log_min - np.log(hc.hist_clear)
    hc["eg"] = hc.groupby(grp).e.transform("mean")
    gm = np.exp(hc.log_min.mean())
    for q in (.8, .9):
        a, b = hc.e.quantile(q), hc.eg.quantile(q)
        print("  clearing, multi-filled n=%d: q%.0f error %.3f -> oracle %.3f; bid needed at typical clear e$%.1f falls e$%.2f" % (len(hc), q * 100, a, b, gm, gm * (np.exp(a) - np.exp(b))))
    print("  clearing error SD %.3f, prof-term part %.3f, within-prof part %.3f" % (hc.e.std(), hc.eg.std(), (hc.e - hc.eg).std()))
    # within-term persistence on rows filled in both windows
    zf = m.merge(d[(d.window_rank == R1AW1) & d.in_model & d.filled][KEY + ["log_min", "seats_open"]].rename(columns={"log_min": "ln2", "seats_open": "so2"}), on=KEY)
    zf["cnt"] = zf.groupby(grp).section.transform("size")
    zf = zf[zf.cnt >= 2]
    print("  sibling deviation persistence R1W1 median -> 1AW1 clearing, both priced: corr %.3f n %d" % ((zf.log_med - zf.groupby(grp).log_med.transform("mean")).corr(zf.ln2 - zf.groupby(grp).ln2.transform("mean")), len(zf)))

    # Does the sibling's R1W1 result help at 1AW1? Is a cheaper sibling really cheaper later?
    z2 = m.merge(d[(d.window_rank == R1AW1) & d.in_model][KEY + ["price_needed", "filled", "seats_open"]].rename(columns={"price_needed": "need2", "filled": "f2", "seats_open": "seats2"}), on=KEY)
    z2["cheap"] = z2.dev < 0
    show(z2[z2.n_sib == 2].groupby("cheap").agg(n=("need2", "size"), fill=("f2", "mean"), need=("need2", "mean"), seats=("seats2", "mean")),
         "1AW1 outcome for cheaper vs dearer sibling at R1W1, two-section profs")
    # Label families
    all_r = d[(d.window_rank == R1W1) & d.in_model & d.had_bids].copy()
    all_r["fam"] = all_r.section.str.replace(r"\d+", "", regex=True)
    all_r["snum2"] = pd.to_numeric(all_r.section.str.extract(r"(\d+)")[0], errors="coerce")
    all_r["band"] = pd.cut(all_r.snum2, [0, 20, 49, 59, 69, 79, 89, 99, 1000], labels=["1-20", "21-49", "50s", "60s", "70s", "80s", "90s", "100+"])
    show(all_r.groupby(["fam", "band"], observed=True).agg(n=("section", "size"), med=("median_bid", "median"), fill=("filled", "mean")).query("n>=30"), "section label families")


# ---------------------------------------------------------------------------
# helpers: fixed-effect OLS by lsqr with cluster bootstrap
# ---------------------------------------------------------------------------
def fe_ols(y, X, fes):
    """OLS of y on X with absorbed categorical fixed effects, via sparse least squares."""
    from scipy import sparse
    from scipy.sparse.linalg import lsqr
    n = len(y)
    mats = [sparse.csr_matrix(np.asarray(X, float))]
    for f in fes:
        codes = pd.factorize(f)[0]
        mats.append(sparse.csr_matrix((np.ones(n), (np.arange(n), codes))))
    A = sparse.hstack(mats).tocsr()
    return lsqr(A, np.asarray(y, float), atol=1e-9, btol=1e-9, iter_lim=4000)[0][: X.shape[1]]


def fe_cluster(frame, ycol, xcols, fecols, cluster="course", reps=60):
    y, X = frame[ycol].values, frame[xcols].values
    fes = [frame[f].values for f in fecols]
    beta = fe_ols(y, X, fes)
    groups = {k: v for k, v in frame.groupby(cluster, sort=False).indices.items()}
    keys = list(groups)
    draws = []
    for _ in range(reps):
        pick = RNG.integers(0, len(keys), len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        draws.append(fe_ols(y[idx], X[idx], [f[idx] for f in fes]))
    se = np.std(draws, axis=0)
    return pd.DataFrame({"coef": beta, "se": se}, index=xcols)


# ---------------------------------------------------------------------------
# B3 seats
# ---------------------------------------------------------------------------
def s_b3(d):
    header("B3 SEATS REMAINING")
    fam = {11: "R1W1", 12: "R1W2", 21: "1A", 22: "1A", 23: "1A", 31: "1B", 32: "1B", 61: "R2", 62: "R2", 63: "R2", 71: "2A", 72: "2A", 73: "2A"}
    m = d[d.in_model & d.regular_session & d.window_rank.isin(REG_RANKS)].copy()
    m["fam"] = pd.Categorical(m.window_rank.map(fam), ["R1W1", "R1W2", "1A", "1B", "R2", "2A"], ordered=True)
    m["sb"] = seat_bin(m.seats)
    r1 = r1w1_table(d)
    m = m.merge(r1, on=KEY, how="left")
    t = m.groupby(["fam", "sb"], observed=True).agg(
        n=("seats", "size"), bids=("had_bids", "mean"), fill=("filled", "mean"),
        need10=("price_needed", lambda s: (s <= 10.5).mean()),
        clear=("min_bid", "median")).reset_index()
    cl = m[m.filled].groupby(["fam", "sb"], observed=True).min_bid.agg(clear_med="median", clear_p10=lambda s: s.quantile(.1), clear_p90=lambda s: s.quantile(.9)).reset_index()
    t = t.drop(columns="clear").merge(cl, on=["fam", "sb"], how="left").set_index(["fam", "sb"])
    show(t, "price and fill by round and seats (raw, confounded by hotness)")

    # hot R1W1 sections only: selection removed by conditioning on section's own R1W1 median
    later = m[(m.window_rank > R1W1) & (m.r1_med >= 40)]
    t = later.groupby(["fam", "sb"], observed=True).agg(n=("seats", "size"), fill=("filled", "mean"), need10=("price_needed", lambda s: (s <= 10.5).mean())).reset_index()
    cl = later[later.filled].assign(ratio=lambda f: f.min_bid / f.r1_med).groupby(["fam", "sb"], observed=True).agg(clear=("min_bid", "median"), ratio_r1med=("ratio", "median")).reset_index()
    show(t.merge(cl, on=["fam", "sb"], how="left").set_index(["fam", "sb"]), "hot sections (own R1W1 median >= 40): later windows by seats")

    # Regressions. Exclude R1W1 from within-section spec because seats there are the whole class.
    z = m[(m.window_rank > R1W1)].copy()
    z["secid"] = z.term + "|" + z.course + "|" + z.section
    z["lseats"] = np.log(z.seats)
    z["lseats_open"] = np.log(z.seats_open.clip(lower=.5))
    z["s1"] = (z.seats == 1).astype(float)
    z["s2"] = (z.seats == 2).astype(float)
    z["s34"] = z.seats.between(3, 4).astype(float)
    z["wfe"] = z.term + z.window_rank.astype(str)
    z["y_fill"] = z.filled.astype(float)
    # (a) within-section fill response
    res = fe_cluster(z, "y_fill", ["lseats"], ["secid", "wfe"], reps=30)
    print("\nP(fill) on log seats, section x term FE + window x term FE:\n", res.round(4).to_string())
    res = fe_cluster(z, "y_fill", ["s1", "s2", "s34"], ["secid", "wfe"], reps=30)
    print("P(fill) seat dummies vs 5+ seats, same FE:\n", res.round(4).to_string())
    f = z[z.filled].copy()
    f = f[f.groupby("secid").seats.transform("size") >= 2]
    res = fe_cluster(f, "log_min", ["lseats"], ["secid", "wfe"], reps=30)
    print("log clearing on log seats, filled rows, same FE, n=%d:\n" % len(f), res.round(4).to_string())
    res = fe_cluster(f, "log_min", ["s1", "s2", "s34"], ["secid", "wfe"], reps=30)
    print("log clearing seat dummies vs 5+ seats, same FE:\n", res.round(4).to_string())
    # (b) between-section with anchor, used for prediction
    g = z[z.filled & z.r1_med.notna()].copy()
    g["lanchor"] = np.log(g.r1_med)
    for lab, s in [("1A/1B", g[g.window_rank.between(21, 32)]), ("R2/2A", g[g.window_rank >= 61])]:
        res = fe_cluster(s, "log_min", ["lanchor", "s1", "s2", "s34"], ["wfe"], reps=30)
        print(f"log clearing on own R1W1 median + seats, {lab}, n={len(s)}:\n", res.round(4).to_string())

    # (c) dispersion of clearing by seats, residual from anchor and window
    g["res"] = np.nan
    for lab, idx in g.groupby("window_rank").groups.items():
        s = g.loc[idx]
        b = np.polyfit(s.lanchor, s.log_min, 1)
        g.loc[idx, "res"] = s.log_min - np.polyval(b, s.lanchor)
    g["sb"] = seat_bin(g.seats)
    show(g.groupby("sb", observed=True).res.agg(n="size", sd="std", p10=lambda s: s.quantile(.1), p90=lambda s: s.quantile(.9)), "residual dispersion of log clearing by seats")

    # (d) In-window drops: is `seats` knowable at open?
    x = m[(m.window_rank > R1W1)].copy()
    x["rel"] = np.select([x.seats_open == 0, x.seats > x.seats_open], ["0 visible at open, seats arrived in window", "some seats arrived in window"], "all visible at open")
    show(x.groupby("rel").agg(n=("seats", "size"), bids=("had_bids", "mean"), fill=("filled", "mean"), need10=("price_needed", lambda s: (s <= 10.5).mean())), "rows by whether seats were visible at window open (proxy)")
    from sklearn.metrics import roc_auc_score
    # AUC of each seat measure for fill, within window, on rows filling or not
    out = []
    for w, s in x.groupby("window_rank"):
        s2 = s[s.seats_open > 0]
        if s2.filled.nunique() < 2:
            continue
        out.append(dict(win=WNAME[w], n=len(s2), share_differ=(s2.seats != s2.seats_open).mean(), auc_seats=roc_auc_score(s2.filled, -s2.seats), auc_open=roc_auc_score(s2.filled, -s2.seats_open)))
    show(pd.DataFrame(out).set_index("win"), "fill AUC: Before Process seats vs seats visible at open (rows visible>0)")


# ---------------------------------------------------------------------------
# B4 sniping
# ---------------------------------------------------------------------------
def b4_cohort(d):
    r1 = r1w1_table(d)
    c = r1[r1.r1_filled].copy()
    c["ptier"] = pd.cut(c.r1_med, [0, 25, 40, 1e4], labels=["<25", "25-40", "40+"], right=False)
    return c


def s_b4(d):
    header("B4 SNIPING: sections that filled in R1W1")
    c = b4_cohort(d)
    print("sections filled at R1W1:", len(c), c.ptier.value_counts().to_dict())
    p = d[d.window_rank.isin(REG_RANKS) & (d.window_rank > R1W1)].merge(c, on=KEY)
    p["seat_now"] = p.seats > 0
    p["vis"] = p.seats_open > 0
    # (a) availability by window. R1W2 and 1AW3 only exist in some years: denominators follow.
    a = p.groupby("window_rank").agg(sections=("seats", "size"), any_seat=("seat_now", "mean"), visible_open=("vis", "mean"),
                                     avg_seats=("seats", lambda s: s[s > 0].mean()),
                                     one_two=("seats", lambda s: s.between(1, 2).mean())).rename(index=WNAME)
    show(a, "availability after filling in R1W1")
    b = p[p.seat_now & (p.prev_after <= 0)].copy()
    b["src"] = np.select([(b.drops > 0) & (b.quota <= 0), (b.quota > 0) & (b.drops <= 0), (b.drops > 0) & (b.quota > 0)], ["drop_only", "quota_only", "both"], "other")
    show(b.groupby("window_rank").src.value_counts(normalize=True).unstack().rename(index=WNAME).fillna(0), "source of seats in windows that started full")
    show(b.src.value_counts().to_frame(), "source counts")

    # First seat by window, and how soon
    order = p[p.seat_now].sort_values(KEY + ["window_rank"]).groupby(KEY).window_rank.first()
    first = c.set_index(KEY).join(order.rename("first")).reset_index()
    vis = p[p.vis].sort_values(KEY + ["window_rank"]).groupby(KEY).window_rank.first()
    first = first.set_index(KEY).join(vis.rename("first_vis")).reset_index()
    first["never"] = first["first"].isna()
    t = first.assign(w=first["first"].map(WNAME).fillna("never")).groupby("ptier", observed=True).w.value_counts(normalize=True).unstack().fillna(0)
    t = t[[w for w in list(WNAME.values())[1:] + ["never"] if w in t.columns]]
    show(t, "first window with any seat (Before Process), by R1W1 median tier")
    for label, ranks in [("by 1A end", (21, 22, 23, 12)), ("by 1B end", (12, 21, 22, 23, 31, 32)), ("by R2 end", (12, 21, 22, 23, 31, 32, 61, 62, 63)), ("by 2A end", REG_RANKS)]:
        print(f"  P(seat at some point {label}) all {first['first'].isin(ranks).mean():.3f} | hot {first[first.ptier == '40+']['first'].isin(ranks).mean():.3f}"
              f" | visible at open: all {first['first_vis'].isin(ranks).mean():.3f} hot {first[first.ptier == '40+']['first_vis'].isin(ranks).mean():.3f}")
    print("  by term type, any seat by 1B end, T1 vs T2:", first.assign(t2=first.term.str.endswith("2"), hit=first["first"].isin((12, 21, 22, 23, 31, 32))).groupby("t2").hit.mean().round(3).to_dict())

    # Structural reserve: seats held back at R1W1 predict release
    res = d[d.window_rank == R1W1][KEY + ["capacity", "opening_vacancy"]].assign(reserve=lambda f: f.capacity - f.opening_vacancy)[KEY + ["reserve"]]
    q = p[p.window_rank == R1AW1].merge(res, on=KEY)
    q["res_b"] = pd.cut(q.reserve, [-100, 0, 4, 9, 1000], labels=["0", "1-4", "5-9", "10+"])
    show(q.groupby("res_b", observed=True).agg(n=("seats", "size"), any_seat=("seat_now", "mean"), quota_seat=("quota", lambda s: (s > 0).mean()), avg_quota=("quota", "mean")), "R1W1-filled sections: 1AW1 seats by capacity-minus-opening reserve")

    # (b) price in windows with seats
    w = p[p.seat_now & p.in_model].copy()
    w["sb12"] = np.where(w.seats <= 2, "1-2", "3+")
    def price_table(s):
        out = s.groupby(["window_rank", "sb12"]).apply(lambda f: pd.Series({
            "n": len(f), "no_bids": (~f.had_bids).mean(), "seats_left": ((f.after_vacancy > 0) & f.had_bids).mean(),
            "fill": f.filled.mean(), "need_le10_5": (f.price_needed <= 10.5).mean(), "need_le15": (f.price_needed <= 15).mean(),
            "fill_below_r1min": (f.filled & (f.min_bid < f.r1_min)).mean(), "fill_above_r1min": (f.filled & (f.min_bid >= f.r1_min)).mean(),
            "med_clear": f.loc[f.filled, "min_bid"].median(), "med_ratio": (f.loc[f.filled, "min_bid"] / f.loc[f.filled, "r1_min"]).median(),
            "med_r1min": f.r1_min.median()}), include_groups=False).reset_index()
        out["win"] = out.window_rank.map(WNAME)
        return out.drop(columns="window_rank").set_index(["win", "sb12"])
    show(price_table(w), "price after R1W1 fill, all filled sections")
    show(price_table(w[w.ptier == "40+"]), "price after R1W1 fill, hot sections (R1W1 median 40+)")

    # (c) placebo: drop seats vs quota seats, section started the window full, 1-2 seats
    s = b[(b.seats <= 2) & b.in_model & b.src.isin(["drop_only", "quota_only"])].copy()
    s["fam"] = s.window_rank.map({12: "R1W2", 21: "1A", 22: "1A", 23: "1A", 31: "1B", 32: "1B", 61: "R2", 62: "R2", 63: "R2", 71: "2A", 72: "2A", 73: "2A"})
    s["fam"] = pd.Categorical(s.fam, ["R1W2", "1A", "1B", "R2", "2A"], ordered=True)
    s["ratio"] = s.min_bid / s.r1_min
    show(s.groupby(["fam", "src"], observed=True).agg(n=("seats", "size"), no_bids=("had_bids", lambda v: 1 - v.mean()), fill=("filled", "mean"),
         le10_5=("price_needed", lambda v: (v <= 10.5).mean()), need_med=("price_needed", "median"), r1min=("r1_min", "median"),
         ratio=("ratio", "median")), "1-2 seat windows that started full, by source: placebo table")
    # controlled gap: LPM of near-10 on drop_only, with r1 price and window-term FE
    s["near10"] = (s.price_needed <= 10.5).astype(float)
    s["fill_f"] = s.filled.astype(float)
    s["lmed"] = np.log(s.r1_med)
    s["drop_only"] = (s.src == "drop_only").astype(float)
    s["s2"] = (s.seats == 2).astype(float)
    s["wfe"] = s.term + s.window_rank.astype(str)
    print("\nLPM controlled for R1W1 price, seats and window-term FE:")
    for fname, ss in s.groupby("fam", observed=True):
        if ss.src.nunique() < 2 or (ss.src == "quota_only").sum() < 25:
            continue
        r = fe_cluster(ss, "near10", ["drop_only", "lmed", "s2"], ["wfe"], reps=40)
        print(f"  {fname}: n={len(ss)} drop_only coef {r.loc['drop_only', 'coef']:.3f} (se {r.loc['drop_only', 'se']:.3f})  lmed {r.loc['lmed', 'coef']:.3f}")

    # e$10 by drop-seats: cap-based maximum saving
    ev = p[p.in_model & (p.drops > 0) & (p.prev_after <= 0)].copy()
    ev["cap"] = ev.window_rank.map(REFUND_CAP)
    ev["paid_proxy"] = ev.r1_med
    ev["refund"] = np.minimum(ev.paid_proxy, ev.cap)
    ev["rebid_price"] = ev.price_needed
    ev["max_save"] = ev.refund - ev.rebid_price
    ev["fam"] = pd.Categorical(ev.window_rank.map(lambda r: {1: "R1/1A", 2: "R1/1A", 3: "1B", 6: "R2", 7: "2A"}[r // 10]), ["R1/1A", "1B", "R2", "2A"], ordered=True)
    show(ev.groupby("fam", observed=True).agg(events=("seats", "size"), cap=("cap", "first"), refund=("refund", "median"), need=("rebid_price", "median"),
                                             save_pos=("max_save", lambda v: (v > 0).mean()), save_5=("max_save", lambda v: (v >= 5).mean()), save_10=("max_save", lambda v: (v >= 10).mean()),
                                             save_med=("max_save", "median")), "upper bound: could a re-bid on this dropped seat have saved money? (paid proxy = R1W1 median)")

    # (d) refund incentive. Drop share among sections filled in R1W1 vs R1W1 price relative to the cap.
    # Outcome: drops in window / enrolled at start. Bins by r1_min (everyone paid at least this).
    p2 = p[p.prev_enr > 0].copy()
    p2["drop_n"] = p2.drops.clip(lower=0)
    p2["fam"] = pd.Categorical(p2.window_rank.map(lambda r: {1: "R1/1A", 2: "R1/1A", 3: "1B", 6: "R2", 7: "2A"}[r // 10]), ["R1/1A", "1B", "R2", "2A"], ordered=True)
    p2["priceb"] = pd.cut(p2.r1_min, [0, 15, 20, 25, 30, 35, 40, 50, 60, 80, 1000], right=True)
    t = p2.groupby(["priceb", "fam"], observed=True).apply(lambda f: f.drop_n.sum() / f.prev_enr.sum() * 100, include_groups=False).unstack()
    n = p2.groupby(["priceb", "fam"], observed=True).size().unstack()
    show(t, "drops per 100 enrolled per window, by section's R1W1 clearing and round")
    show(n, "cell counts for the above")

    # (e) overpayment gap and price-above-cap regressions
    z = p2.copy()
    z["dr"] = (z.drop_n / z.prev_enr) * 100
    z["lmin"] = np.log(z.r1_min)
    z["gap"] = np.log(z.r1_med / z.r1_min)
    z["lseats"] = np.log(z.r1_seats)
    z["above_cap"] = (z.r1_min > z.window_rank.map(REFUND_CAP)).astype(float)
    z["wfe"] = z.term + z.window_rank.astype(str)
    print("\nDrop rate per 100 enrolled on gap, price, seats, window-term FE:")
    for fname, ss in z.groupby("fam", observed=True):
        r = fe_cluster(ss, "dr", ["gap", "lmin", "lseats", "above_cap"], ["wfe"], reps=40)
        print(f"  {fname}: n={len(ss)}", {k: (round(r.loc[k, 'coef'], 3), round(r.loc[k, 'se'], 3)) for k in r.index}, "mean", round(ss.dr.mean(), 3))
    # Local jump at each cap, using only sections priced within e$10 of the cap
    print("\nLocal comparison at the cap: drops per 100 enrolled, sections with R1W1 min in [cap-10,cap] vs (cap,cap+10]")
    for fname, ss in z.groupby("fam", observed=True):
        cap = ss.window_rank.map(REFUND_CAP)
        lo = ss[(ss.r1_min > cap - 10) & (ss.r1_min <= cap)]
        hi = ss[(ss.r1_min > cap) & (ss.r1_min <= cap + 10)]
        print(f"  {fname}: below {lo.drop_n.sum() / max(lo.prev_enr.sum(), 1) * 100:.3f} (n {len(lo)}), above {hi.drop_n.sum() / max(hi.prev_enr.sum(), 1) * 100:.3f} (n {len(hi)})")

    # (g) economics: hold a seat at b, drop in window t and re-bid p.
    # Proxy for the world the dropper enters: rows that started full with 1 seat in window t.
    print("\nDrop-and-rebid economics. w = P(win) in 1-seat windows that started full.")
    rows = []
    base = w[(w.seats == 1) & (w.prev_after <= 0)].copy()
    base["need"] = base.price_needed
    for scope, s in [("all R1W1-filled", base), ("hot 40+", base[base.ptier == "40+"]), ("warm 25-40", base[base.ptier == "25-40"])]:
        for lab, ranks in [("1A", (21, 22, 23)), ("1B", (31, 32)), ("R2", (61, 62, 63)), ("2A", (71, 72, 73))]:
            f = s[s.window_rank.isin(ranks)]
            if len(f) < 20:
                continue
            cap = REFUND_CAP[ranks[0]]
            for frac in (.5, .75, 1.0):
                b_ = f.r1_med.values
                refund = np.minimum(b_, cap)
                bid = np.maximum(10.0, frac * refund)
                win = f.need.values < bid + 1e-9
                # Equal to clearing ties: price_needed has the +0.01 so the comparison is safe
                save_if_win = refund - bid
                wrate = win.mean()
                vstar = np.mean(refund + wrate * save_if_win / max(1 - wrate, 1e-9))
                rows.append(dict(scope=scope, round=lab, n=len(f), cap=cap, paid=np.median(b_), rebid_frac_of_refund=frac,
                                 rebid=np.median(bid), p_win=wrate, net_save_if_win=np.median(save_if_win),
                                 exp_save_money=(win * save_if_win).mean(), forfeit_if_lose=np.mean(b_ - refund), breakeven_value=vstar))
    show(pd.DataFrame(rows).set_index(["scope", "round", "rebid_frac_of_refund"]), "drop-and-rebid economics")


# ---------------------------------------------------------------------------
# B4 extension: what do e$10 outcomes actually consist of?
# ---------------------------------------------------------------------------
def s_b4x(d):
    header("B4x: anatomy of e$10 outcomes in 1-2 seat windows, sections filled in R1W1")
    c = b4_cohort(d)
    p = d[d.in_model & d.window_rank.isin(REG_RANKS) & (d.window_rank > R1W1) & d.seats.between(1, 2)].merge(c, on=KEY)
    p["outcome"] = np.select(
        [~p.had_bids, (p.after_vacancy > 0), p.filled & (p.min_bid <= 10.5), p.filled & (p.min_bid <= 15), p.filled & (p.min_bid < p.r1_min), p.filled],
        ["no bidder", "bidder(s), seat left over", "filled <=10.50", "filled 10.51-15", "filled >15 but below R1W1 min", "filled at or above R1W1 min"], "other")
    t = p.groupby("window_rank").outcome.value_counts(normalize=True).unstack().fillna(0).rename(index=WNAME)
    t = t[["no bidder", "bidder(s), seat left over", "filled <=10.50", "filled 10.51-15", "filled >15 but below R1W1 min", "filled at or above R1W1 min"]]
    t.insert(0, "n", p.groupby("window_rank").size().rename(index=WNAME))
    show(t, "outcome of 1-2 seat windows, R1W1-filled sections")
    t = p[p.ptier == "40+"].groupby("window_rank").outcome.value_counts(normalize=True).unstack().fillna(0).rename(index=WNAME)
    show(t, "same, hot sections")
    # all sections, not just R1W1-filled
    q = d[d.in_model & d.regular_session & d.window_rank.isin(REG_RANKS) & (d.window_rank >= R2W1) & d.seats.between(1, 2)].copy()
    q["outcome"] = np.select([~q.had_bids, q.after_vacancy > 0, q.filled & (q.min_bid <= 10.5), q.filled], ["no bidder", "seat left", "filled<=10.50", "filled>10.50"], "other")
    t = q.groupby("window_rank").outcome.value_counts(normalize=True).unstack().fillna(0).rename(index=WNAME)
    t.insert(0, "n", q.groupby("window_rank").size().rename(index=WNAME))
    show(t, "all sections, R2 and 2A, 1-2 seats")

    # Ceiling on sniping: drop then someone actually wins the section cheaply, same or next window.
    # A re-bidder must appear as a bidder, so a no-bid window cannot be a sniper's re-bid.
    x = d[d.in_model & d.window_rank.isin(REG_RANKS) & (d.window_rank > R1W1)].merge(c, on=KEY).copy()
    x = x.sort_values(KEY + ["window_rank"])
    x["cap"] = x.window_rank.map(REFUND_CAP)
    x["drop_here"] = (x.drops > 0).astype(int)
    x["drop_prev"] = x.groupby(KEY).drop_here.shift(1).fillna(0).astype(int)
    x["seatflow"] = x.drops.clip(lower=0)
    x["refund_paid_med"] = np.minimum(x.r1_med, x.cap)
    x["buy_price"] = x.min_bid
    x["candidate"] = x.had_bids & ((x.drop_here + x.drop_prev) > 0) & ((x.seats - x.after_vacancy) > 0)
    x["save_med"] = x.refund_paid_med - x.buy_price
    x["fam"] = pd.Categorical(x.window_rank.map(lambda r: {1: "R1/1A", 2: "R1/1A", 3: "1B", 6: "R2", 7: "2A"}[r // 10]), ["R1/1A", "1B", "R2", "2A"], ordered=True)
    t = x.groupby("fam", observed=True).agg(drops=("seatflow", "sum"), windows_with_drop=("drop_here", "sum"), candidate_wins=("candidate", "sum"),
                                            ge5=("save_med", lambda s: 0))
    cand = x[x.candidate]
    t["wins_saving_ge5"] = cand[cand.save_med >= 5].groupby("fam", observed=True).size()
    t["wins_saving_ge10"] = cand[cand.save_med >= 10].groupby("fam", observed=True).size()
    t = t.drop(columns="ge5")
    t["ceiling_share_of_drops_ge5"] = t.wins_saving_ge5 / t.drops
    t["ceiling_share_of_drops_ge10"] = t.wins_saving_ge10 / t.drops
    show(t, "ceiling on profitable re-bids (R1W1-filled sections; lowest winning bid vs R1W1 median payer's refund)")
    tot = t[["drops", "wins_saving_ge5", "wins_saving_ge10"]].sum()
    print("overall ceiling: ge5", round(tot.wins_saving_ge5 / tot.drops, 3), "ge10", round(tot.wins_saving_ge10 / tot.drops, 3))
    # Same statistic in the sections' R1W1-winner base
    print("R1W1 seats sold in cohort:", int(c.r1_seats.sum()), " drops in cohort after R1W1:", int(x.seatflow.sum()),
          " i.e. drops per R1W1 seat sold:", round(x.seatflow.sum() / c.r1_seats.sum(), 3))

    # Late-arrival fingerprint in 2A vs R2, reappeared at e$10 with an actual bidder
    t2 = p.assign(new=p.prev_after <= 0)
    show(t2.groupby(["new", pd.cut(t2.window_rank, [0, 30, 40, 70, 80], labels=["1A/R1", "1B", "R2", "2A"])], observed=True).agg(
        n=("seats", "size"), nobid=("had_bids", lambda s: 1 - s.mean()), fill=("filled", "mean"), fill10=("min_bid", lambda s: (s <= 10.5).mean())),
        "1-2 seats: started full (new seats) vs carried over from previous window")


# ---------------------------------------------------------------------------
# B5 friends
# ---------------------------------------------------------------------------
def s_b5(d):
    header("B5 BIDDING WITH FRIENDS")
    m = d[d.in_model & d.regular_session & d.had_bids & d.window_rank.isin(REG_RANKS)].copy()
    m["w"] = m.seats - m.after_vacancy
    # With exactly two winners, min and median reveal both winning bids.
    two = m[m.w == 2].copy()
    two["lo"] = two.min_bid
    two["hi"] = (2 * two.median_bid - two.min_bid).round(2)
    two = two[two.hi >= two.lo]
    two["gap"] = (two.hi - two.lo).round(2)
    two["band"] = np.floor(two.lo / 2) * 2
    two["kind"] = np.where(two.filled, "filled (top 2)", "undersubscribed (only 2)")
    out = []
    for kind, s in list(two.groupby("kind")) + [("all", two)]:
        s = s[s.lo > 10.5]  # drop the legal floor, where equal bids are forced focal points
        obs = dict(equal=(s.gap == 0).mean(), le050=(s.gap <= .5).mean(), le1=(s.gap <= 1).mean(), le2=(s.gap <= 2).mean())
        nul = []
        for _ in range(300):
            perm = s.groupby(["window_group", "band"]).hi.transform(lambda v: RNG.permutation(v.values))
            g = (perm - s.lo).abs().round(2)
            nul.append(dict(equal=(g == 0).mean(), le050=(g <= .5).mean(), le1=(g <= 1).mean(), le2=(g <= 2).mean()))
        nul = pd.DataFrame(nul)
        for k in obs:
            out.append(dict(kind=kind, n=len(s), stat=k, observed=obs[k], placebo=nul[k].mean(), p95=nul[k].quantile(.95), excess=obs[k] - nul[k].mean()))
    show(pd.DataFrame(out).set_index(["kind", "stat"]), "two-winner windows above e$10.50: winning-bid gap vs shuffled placebo")

    # Focal-value concentration: how often is a two-winner equal bid a round number?
    eq = two[(two.gap == 0) & (two.lo > 10.5)]
    print("equal pairs:", len(eq), " at integer:", round((eq.lo % 1 == 0).mean(), 3), " at multiple of 5:", round((eq.lo % 5 == 0).mean(), 3))

    # Parity of winner counts in undersubscribed windows, and of drops.
    u = m[(m.after_vacancy > 0) & (m.window_rank >= R1BW1)]
    u = u[u.seats >= 6]
    c = u.w.clip(upper=12).value_counts().sort_index()
    p = c / c.sum()
    show(pd.DataFrame({"count": c, "share": p, "local_ratio": [np.nan] + [p.iloc[i] ** 2 / (p.iloc[i - 1] * p.iloc[i + 1]) if i + 1 < len(p) else np.nan for i in range(1, len(p))]}),
         "winner counts, undersubscribed windows with 6+ seats, 1B onward (Poisson ratio = (k+1)/k; Poisson mixtures lower)")
    drops = d[d.in_model & d.regular_session & (d.window_rank >= R1BW1) & (d.drops > 0) & d.window_rank.isin(REG_RANKS)]
    c = drops.drops.clip(upper=8).value_counts().sort_index()
    p = c / c.sum()
    show(pd.DataFrame({"count": c, "share": p, "local_ratio": [np.nan] + [p.iloc[i] ** 2 / (p.iloc[i - 1] * p.iloc[i + 1]) if i + 1 < len(p) else np.nan for i in range(1, len(p))]}), "net drops per window, 1B onward")

    # Does a 2-seat window sell out more than independence from 1-seat fill would imply?
    # Under single independent bidders P(fill|2 seats) <= P(fill|1 seat); friends could only raise it. Conditional on hotness.
    c0 = b4_cohort(d)
    q = d[d.in_model & d.window_rank.isin(REG_RANKS) & (d.window_rank >= R2W1)].merge(c0, on=KEY)
    show(q[q.seats.between(1, 3)].groupby(["ptier", "seats"], observed=True).agg(n=("seats", "size"), fill=("filled", "mean"), bids=("had_bids", "mean")), "fill by seats, R2+, R1W1-filled sections")


# ---------------------------------------------------------------------------
# B6 inflation
# ---------------------------------------------------------------------------
def twoway(frame, ycol, reps=120):
    """log y = pair FE + term FE, cluster bootstrap by course. Returns term index relative to term 0."""
    terms = sorted(frame.term_seq.unique())
    def fit(f):
        X = pd.get_dummies(f.term_seq).reindex(columns=terms, fill_value=0).iloc[:, 1:].astype(float).values
        return fe_ols(f[ycol].values, X, [f.pair.values])
    beta = fit(frame)
    groups = list(frame.groupby("course", sort=False).indices.values())
    draws = []
    for _ in range(reps):
        pick = RNG.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        f = frame.iloc[idx]
        if f.term_seq.nunique() < len(terms):
            continue
        draws.append(fit(f))
    draws = np.array(draws)
    return terms, beta, draws


def s_b6(d):
    header("B6 INFLATION, RISK APPETITE, MOOD")
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof].copy()
    r["n_terms"] = r.groupby("pair").term.transform("nunique")
    r2 = r[r.n_terms >= 2].copy()
    labels = {i: t for i, t in zip(d.term_seq, d.term)}
    res = {}
    for name, s, col in [("log median (bids)", r2[r2.had_bids], "log_med"), ("log clearing (filled)", r2[r2.filled & (r2.groupby("pair").filled.transform("sum") >= 2)], "log_min")]:
        terms, beta, draws = twoway(s, col)
        cols = [labels[t] for t in terms[1:]]
        res[name] = pd.Series(beta, index=cols)
        res[name + " se"] = pd.Series(draws.std(axis=0), index=cols)
        # contrasts
        t2_idx = [i for i, t in enumerate(terms[1:]) if t % 2 == 1]
        t1_idx = [i for i, t in enumerate(terms[1:]) if t % 2 == 0]
        t2m = beta[t2_idx].mean() - np.r_[beta[t1_idx], 0].mean()
        t2d = draws[:, t2_idx].mean(axis=1) - (draws[:, t1_idx].sum(axis=1) / (len(t1_idx) + 1))
        trend = np.polyfit(np.r_[0, np.array(terms[1:])], np.r_[0, beta], 1)[0]
        tr_d = [np.polyfit(np.r_[0, np.array(terms[1:])], np.r_[0, dd], 1)[0] for dd in draws]
        print(f"{name}: T2 minus T1 {t2m:.4f} (se {t2d.std():.4f}), trend per term {trend:.4f} (se {np.std(tr_d):.4f}), n {len(s)}")
    show(pd.DataFrame(res), "term effects relative to 2022-23 T1, same course-prof pairs (pair FE)")
    lpm = r2.assign(y=r2.filled.astype(float))
    terms, beta, draws = twoway(lpm, "y", reps=60)
    show(pd.DataFrame({"fill_index": beta, "se": draws.std(axis=0)}, index=[labels[t] for t in terms[1:]]), "fill probability term effects (LPM with pair FE)")

    # Same pairs, consecutive same-type terms. Raw e$ shift and share up.
    base = r[r.had_bids].groupby(["term_seq", "pair"]).agg(med=("median_bid", "mean"), lmed=("log_med", "mean")).reset_index()
    a = base.copy()
    a["term_seq"] += 2
    j = base.merge(a, on=["term_seq", "pair"], suffixes=("", "_lag"))
    j["dl"] = j.lmed - j.lmed_lag
    show(j.groupby("term_seq").agg(pairs=("dl", "size"), mean_dlog=("dl", "mean"), median_dlog=("dl", "median"), de_mean=("med", lambda s: (s - j.loc[s.index, "med_lag"]).mean()), share_up=("dl", lambda s: (s > 0).mean()), sd_dlog=("dl", "std")).rename(index=labels),
         "same pairs vs last same-type term")

    # T1 vs T2 in the same AY, same pairs
    aa = base.copy()
    aa["ay"] = aa.term_seq // 2
    t1 = aa[aa.term_seq % 2 == 0]
    t2 = aa[aa.term_seq % 2 == 1]
    k = t1.merge(t2, on=["ay", "pair"], suffixes=("_t1", "_t2"))
    k["dl"] = k.lmed_t2 - k.lmed_t1
    print("\nsame pair, T2 minus T1 of the same AY: mean dlog %.4f (se %.4f, n %d), e$ %.2f; by AY %s" % (k.dl.mean(), k.dl.std() / np.sqrt(len(k)), len(k), (k.med_t2 - k.med_t1).mean(), k.groupby("ay").dl.mean().round(3).to_dict()))

    # Budget-side accounting: total e$ spent per term (winners x median), per window group
    sp = d[d.window_rank.isin(REG_RANKS) & d.had_bids].copy()
    sp["spend"] = (sp.seats - sp.after_vacancy).clip(lower=0) * sp.median_bid
    sp["w"] = (sp.seats - sp.after_vacancy).clip(lower=0)
    t = sp.groupby("term").agg(spend=("spend", "sum"), seats_won=("w", "sum"))
    t["avg_paid"] = t.spend / t.seats_won
    show(t, "approx e$ spent (winners x median) by term")

    # Min-median gap
    f = r[r.filled & (r.r1_seats if "r1_seats" in r else r.seats) >= 5].copy() if False else r[r.filled & (r.seats >= 5)].copy()
    f["gap"] = np.log(f.median_bid / f.min_bid)
    f["gap_e"] = f.median_bid - f.min_bid
    print("\nR1W1 filled sections with 5+ seats: gap (log) mean %.3f, median %.3f; e$ median %.2f" % (f.gap.mean(), f.gap.median(), f.gap_e.median()))
    show(f.groupby("term").agg(n=("gap", "size"), gap=("gap", "median"), gap_e=("gap_e", "median"), min=("min_bid", "median"), med=("median_bid", "median")), "gap by term")
    pg = f.groupby(["term_seq", "pair"]).agg(gap=("gap", "mean"), lmin=("log_min", "mean"), lmed=("log_med", "mean"), seats=("seats", "mean")).reset_index()
    a = pg.copy()
    a["term_seq"] += 2
    j = pg.merge(a, on=["term_seq", "pair"], suffixes=("", "_lag"))
    print("pair-level persistence of gap, year on year: corr %.3f (n %d)" % (j.gap.corr(j.gap_lag), len(j)))
    j["abs_dmin"] = (j.lmin - j.lmin_lag).abs()
    j["dmin"] = j.lmin - j.lmin_lag
    X = np.c_[np.ones(len(j)), j.gap_lag, j.lmin_lag, np.log(j.seats_lag)]
    b = np.linalg.lstsq(X, j.abs_dmin, rcond=None)[0]
    print("|dlog min| on lag gap, lag log min, lag log seats: coefs", np.round(b, 3), " corr(|dlogmin|, lag gap)", round(j.abs_dmin.corr(j.gap_lag), 3))
    j["gt"] = pd.qcut(j.gap_lag, 3, labels=["low gap", "mid gap", "high gap"])
    # Ex-ante test: bid last year's min / median this year.
    show(j.groupby("gt", observed=True).agg(n=("gap", "size"), lag_gap=("gap_lag", "mean"), mean_abs=("abs_dmin", "mean"), sd_d=("dmin", "std"), mean_d=("dmin", "mean")), "next-year change in clearing by lagged gap tercile (filled both years)")

    # Bid-level test with all sections incl. not filled: win rate at last year's min and median
    hist = history_table(d)
    h = r.merge(hist[["term_seq", "pair", "hist_clear", "hist_med"]], on=["term_seq", "pair"], how="inner").dropna(subset=["hist_clear"])
    lastgap = np.log(h.hist_med / h.hist_clear)
    h["gt"] = pd.qcut(lastgap, 3, labels=["low gap", "mid gap", "high gap"])
    h["win_at_min"] = h.hist_clear + .01 >= h.price_needed
    h["win_at_med"] = h.hist_med >= h.price_needed
    h["over"] = (h.hist_med - h.price_needed)
    show(h.groupby("gt", observed=True).agg(n=("seats", "size"), gap=("hist_med", lambda s: 0), win_at_lag_min=("win_at_min", "mean"), win_at_lag_med=("win_at_med", "mean"), lag_min=("hist_clear", "median"), lag_med=("hist_med", "median"), fill=("filled", "mean")).drop(columns="gap"),
         "win rate of bidding last same-type term's min or median, by last term's gap tercile (ex ante)")

    # Same-term gap and the next window's move
    g2 = f[KEY + ["gap", "log_min", "log_med", "t2"]].merge(
        d[(d.window_rank == R1AW1) & d.in_model & d.filled][KEY + ["log_min", "seats"]].rename(columns={"log_min": "lmin2", "seats": "s2"}), on=KEY)
    g2["rise"] = g2.lmin2 - g2.log_min
    print("same-term: corr(R1W1 gap, 1AW1 clearing rise over R1W1 min): %.3f (n %d); mean rise %.3f" % (g2.gap.corr(g2.rise), len(g2), g2.rise.mean()))

    # Mood: does a term's R1W1 shock pass through to later windows of the same term?
    sh = []
    for w in [R1W1, R1AW1, R1AW2, R1BW1, R2W1, R2W2]:
        z = d[(d.window_rank == w) & d.in_model & d.regular_session & d.has_prof & d.filled].groupby(["term_seq", "pair"]).log_min.mean().reset_index()
        a = z.copy()
        a["term_seq"] += 2
        jj = z.merge(a, on=["term_seq", "pair"], suffixes=("", "_lag"))
        s = (jj.log_min - jj.log_min_lag).groupby(jj.term_seq).mean().rename(WNAME[w])
        sh.append(s)
    z = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof & d.had_bids].groupby(["term_seq", "pair"]).log_med.mean().reset_index()
    a = z.copy()
    a["term_seq"] += 2
    jj = z.merge(a, on=["term_seq", "pair"], suffixes=("", "_lag"))
    sh.insert(0, (jj.log_med - jj.log_med_lag).groupby(jj.term_seq).mean().rename("R1W1med"))
    sh = pd.concat(sh, axis=1)
    show(sh.rename(index=labels), "term shock: mean dlog vs last same-type term, by window (same pairs)")
    print("corr of term shocks with R1W1 median shock (n=%d):\n" % len(sh), sh.corr()["R1W1med"].round(3).to_string())

    # Out-of-time section-level value of knowing the mood.
    from sklearn.linear_model import LinearRegression
    r1 = r1w1_table(d)
    # Term shock for term t from R1W1 only; school-term shock too.
    rr = r[r.had_bids].groupby(["term_seq", "pair", "course_school"]).log_med.mean().reset_index()
    a = rr.drop(columns="course_school").copy()
    a["term_seq"] += 2
    jr = rr.merge(a, on=["term_seq", "pair"], suffixes=("", "_lag"))
    jr["d"] = jr.log_med - jr.log_med_lag
    mood = jr.groupby("term_seq").d.mean().rename("mood")
    mood_s = jr.groupby(["term_seq", "course_school"]).d.mean().rename("mood_school").reset_index()
    rows = []
    for w, nm in [(R1AW1, "1AW1"), (R1AW2, "1AW2"), (R1BW1, "1BW1"), (R2W1, "R2W1")]:
        z = d[(d.window_rank == w) & d.in_model & d.regular_session & d.has_prof & d.filled].merge(r1, on=KEY).dropna(subset=["r1_med"]).copy()
        same = d[(d.window_rank == w) & d.in_model & d.has_prof & d.filled].groupby(["term_seq", "pair"]).log_min.mean().rename("lag_lc").reset_index()
        same["term_seq"] += 2
        z = z.merge(same, on=["term_seq", "pair"], how="left")
        z["has_lag"] = z.lag_lc.notna().astype(float)
        z["lag_lc"] = z.lag_lc.fillna(np.log(10))
        z = z.merge(mood, on="term_seq", how="left").merge(mood_s, on=["term_seq", "course_school"], how="left")
        z["mood"] = z.mood.fillna(0)
        z["mood_school"] = z.mood_school.fillna(0)
        z["lmed"] = np.log(z.r1_med)
        z["ls"] = np.log(z.seats_open.clip(lower=.5))
        base_x = ["lmed", "ls", "lag_lc", "has_lag"]
        for t in sorted(z.term_seq.unique()):
            if t < 4:
                continue
            tr, te = z[z.term_seq < t], z[z.term_seq == t]
            row = dict(window=nm, term=t, n=len(te))
            for lab, xs in [("base", base_x), ("+mood", base_x + ["mood"]), ("+school", base_x + ["mood_school"])]:
                mdl = LinearRegression().fit(tr[xs], tr.log_min)
                e = te.log_min - mdl.predict(te[xs])
                row[lab] = np.abs(e).mean()
                row[lab + "_bias"] = e.mean()
            rows.append(row)
    t = pd.DataFrame(rows)
    show(t.groupby("window")[["n", "base", "+mood", "+school", "base_bias", "+mood_bias"]].mean(), "out-of-time MAE of log clearing: does R1W1 mood help later windows?")
    print("overall: base %.4f +mood %.4f +school %.4f" % (t.base.mean(), t["+mood"].mean(), t["+school"].mean()))
    print("terms where +mood beat base:", (t["+mood"] < t.base).sum(), "of", len(t))


# ---------------------------------------------------------------------------
# Digits: focal bids
# ---------------------------------------------------------------------------
def s_digits(d):
    header("FOCAL BIDS: cents of the clearing price")
    f = d[d.in_model & d.filled & (d.min_bid > 10.5)].copy()
    cents = (f.min_bid * 100).round().astype(int) % 100
    t = cents.value_counts(normalize=True).head(14)
    print(t.round(4).to_string())
    print("share cents==00:", round((cents == 0).mean(), 3), " uniform would be 0.01")
    print("share multiple of 5.00:", round(((f.min_bid % 5).abs() < 1e-9).mean(), 3))
    # Payoff from pricing just over a round number: share of filled windows whose clearing lands exactly on a round number
    for lo, hi in [(10.5, 20), (20, 30), (30, 50), (50, 100)]:
        s = f[(f.min_bid > lo) & (f.min_bid <= hi)]
        c = (s.min_bid * 100).round().astype(int) % 100
        print(f"  ({lo},{hi}] n={len(s)} cents00 {(c == 0).mean():.3f} mult5 {((s.min_bid % 5).abs() < 1e-9).mean():.3f} cents01 {(c == 1).mean():.3f} cents88 {(c == 88).mean():.3f} cents50 {(c == 50).mean():.3f}")
    # Median heaps
    m = d[d.in_model & d.had_bids & (d.median_bid > 10.5)]
    c = (m.median_bid * 100).round().astype(int) % 100
    print("median: cents00", round((c == 0).mean(), 3))


# ---------------------------------------------------------------------------
# B5 extension: are exact ties real, or one bid counted twice?
# ---------------------------------------------------------------------------
def s_b5x(d):
    header("B5x: exact-tie fingerprint, artefact checks")
    m = d[d.in_model & d.regular_session & d.had_bids & d.window_rank.isin(REG_RANKS)].copy()
    m["w"] = m.seats - m.after_vacancy
    m["consistent"] = (m.enrolled == m.opening_vacancy - m.after_vacancy)
    m["band"] = np.floor(m.min_bid / 2) * 2
    m = m[(m.min_bid > 10.5)]
    rows = []
    for k in (2, 3, 4, 5, 6, 8):
        s = m[(m.w == k) & m.consistent]
        eq = (s.min_bid == s.median_bid)
        # placebo: median shuffled inside window group x band
        nul = []
        for _ in range(200):
            perm = s.groupby(["window_group", "band"]).median_bid.transform(lambda v: RNG.permutation(v.values))
            nul.append((perm == s.min_bid).mean())
        ints = (s[eq].min_bid % 1 == 0).mean()
        rows.append(dict(k=k, n=len(s), eq=eq.mean(), placebo=np.mean(nul), integer_share_of_equal=ints))
    show(pd.DataFrame(rows).set_index("k"), "min == median by number of winners (k=2: both tie; k=3: two lowest tie; k=5: three lowest tie)")
    two = m[(m.w == 2) & m.consistent].copy()
    two["iseq"] = two.min_bid == two.median_bid
    two["cents"] = (two.min_bid * 100).round().astype(int) % 100
    print("share of k=2 by round:", two.groupby("round").iseq.agg(["mean", "size"]).round(3).to_dict("index"))
    print("k=2, by seats==2 (fill) vs seats>2:", two.groupby(two.seats == 2).iseq.mean().round(3).to_dict())
    print("k=2 by term:", two.groupby("term").iseq.mean().round(3).to_dict())
    # Later-window check: after an equal pair, does a seat bounce back next window more than after unequal pair?
    d2 = d.sort_values(KEY + ["window_rank"]).copy()
    d2["next_drops"] = d2.groupby(KEY).drops.shift(-1)
    t = two.merge(d2[KEY + ["window_rank", "next_drops"]], on=KEY + ["window_rank"], how="left")
    print("next-window net drops after equal vs unequal two-winner windows:", t.groupby("iseq").next_drops.mean().round(3).to_dict())
    # Is one-bid-counted-twice plausible? single-bid cents profile vs equal-pair cents profile vs unequal lows
    one = m[(m.w == 1) & m.consistent]
    prof = lambda s: {"c00": round(((s * 100).round().astype(int) % 100 == 0).mean(), 3), "c88/89/99": round(((s * 100).round().astype(int) % 100).isin([88, 89, 99]).mean(), 3)}
    print("cents profile: single bids", prof(one.min_bid), " equal pairs", prof(two[two.iseq].min_bid), " unequal lows", prof(two[~two.iseq].min_bid))
    # Independent-tie prediction: chance two bids from the single-bid price distribution in the same e$2 band match exactly
    vc = one.groupby(["window_group", "band"]).min_bid.value_counts(normalize=True)
    print("independent-tie benchmark from single bids: %.4f" % (vc ** 2).groupby(["window_group", "band"]).sum().mean())


# ---------------------------------------------------------------------------
# Strategy simulation
# ---------------------------------------------------------------------------
TARGETS = [.3, .5, .65, .8, .9]
LADDER = [11, 21, 22, 23, 31, 32, 61, 62, 63, 71, 72, 73]
FAM = {11: "R1W1", 12: "R1W2", 21: "1AW1", 22: "1Alate", 23: "1Alate", 31: "1B", 32: "1B", 61: "R2W1", 62: "R2late", 63: "R2late", 71: "2A", 72: "2A", 73: "2A"}
TEST_TERMS = [4, 5, 6, 7]


def build_universe(d):
    """Section-window table with only what is knowable at window open, plus outcomes."""
    hist = history_table(d)
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session].copy()
    r["has_prof_row"] = r.has_prof
    base = r[KEY + ["term_seq", "t2", "pair", "course", "section", "instructor"]].drop_duplicates() if False else r[KEY + ["term_seq", "t2", "pair", "instructor"]]
    base = base.merge(hist[["term_seq", "pair", "hist_med", "hist_clear", "hist_fill"]], on=["term_seq", "pair"], how="left")
    # course-level fallback from the last same-type term
    cr = d[(d.window_rank == R1W1) & d.in_model & d.had_bids].groupby(["term_seq", "course"]).median_bid.apply(lambda s: np.exp(np.log(s).mean())).rename("cm").reset_index()
    cr["t2"] = cr.term_seq % 2
    fb = []
    for t in sorted(cr.term_seq.unique()):
        p = cr[(cr.term_seq < t) & (cr.t2 == t % 2)].sort_values("term_seq").groupby("course").tail(1)[["course", "cm"]].copy()
        p["term_seq"] = t
        fb.append(p)
    base = base.merge(pd.concat(fb), on=["term_seq", "course"], how="left")
    base = add_tier(base)
    base["anchor0"] = base.hist_med.fillna(base.cm).fillna(15.0)
    r1 = r1w1_table(d)
    base = base.merge(r1, on=KEY, how="left")
    base["r1class"] = np.select(
        [base.r1_filled & (base.r1_med >= 40), base.r1_filled & (base.r1_med >= 25), base.r1_filled,
         base.r1_bids.fillna(False).astype(bool) & (base.r1_med >= 25), base.r1_bids.fillna(False).astype(bool)],
        ["F40", "F25", "F0", "U25", "U0"], "N")
    base["anchor1"] = base.r1_med.fillna(base.anchor0)
    w = d[d.in_model & d.regular_session & d.window_rank.isin(REG_RANKS)][KEY + ["window_rank", "seats", "seats_open", "price_needed", "filled", "min_bid", "median_bid", "had_bids", "prev_after"]]
    u = w.merge(base, on=KEY)
    return u, base


def quantile_bids(u):
    """For each test term, learn price/anchor quantiles from earlier terms only, per window and cell."""
    u = u.copy()
    u["is_r1"] = u.window_rank == R1W1
    u["anchor"] = np.where(u.is_r1, u.anchor0, u.anchor1)
    u["ratio"] = u.price_needed / u.anchor
    u["so"] = u.seats_open
    u["sbin"] = pd.cut(u.so.clip(lower=0), [-1, 0, 1, 2, 4, 9, 10000], labels=["0", "1", "2", "3-4", "5-9", "10+"]).astype(str)
    u["seatc"] = pd.cut(u.seats, [0, 9, 29, 10000], labels=["<10", "10-29", "30+"]).astype(str)
    u["cell"] = np.where(u.is_r1, u.tier.astype(str) + "|" + u.seatc, u.r1class + "|" + u.sbin)
    u["cell2"] = np.where(u.is_r1, u.tier.astype(str), u.r1class)
    u["fam"] = u.window_rank.map(FAM)
    frames = []
    for t in TEST_TERMS:
        tr = u[(u.term_seq < t) & (u.term_seq >= 2 if False else True)]
        tr = tr[(~tr.is_r1) | tr.hist_med.notna() | (tr.term_seq >= 2)]
        tr = tr[tr.so > 0]
        te = u[u.term_seq == t].copy()
        for q in TARGETS:
            a = tr.groupby(["window_rank", "cell"]).ratio.quantile(q).rename("q1")
            an = tr.groupby(["window_rank", "cell"]).size().rename("n1")
            b = tr.groupby(["fam", "cell"]).ratio.quantile(q).rename("q2")
            bn = tr.groupby(["fam", "cell"]).size().rename("n2")
            c = tr.groupby(["fam", "cell2"]).ratio.quantile(q).rename("q3")
            x = te.join(a, on=["window_rank", "cell"]).join(an, on=["window_rank", "cell"]).join(b, on=["fam", "cell"]).join(bn, on=["fam", "cell"]).join(c, on=["fam", "cell2"])
            ratio = np.where(x.n1.fillna(0) >= 25, x.q1, np.where(x.n2.fillna(0) >= 25, x.q2, x.q3))
            te[f"bid{int(q * 100)}"] = np.maximum(10.0, np.round(x.anchor.values * ratio, 2))
        frames.append(te)
    return pd.concat(frames, ignore_index=True)


def run_policy(q, policy, visible=True):
    """Evaluate a ladder. policy = list of (window, target%)."""
    q = q.set_index(KEY)
    sections = q.index.unique()
    won = pd.Series(False, index=sections)
    paid = pd.Series(np.nan, index=sections)
    when = pd.Series(np.nan, index=sections)
    for win, tgt in policy:
        f = q[q.window_rank == win]
        f = f[f.seats_open > 0] if visible else f[f.seats > 0]
        f = f[~won.reindex(f.index).values]
        ok = f[f[f"bid{tgt}"] >= f.price_needed]
        won.loc[ok.index] = True
        paid.loc[ok.index] = ok[f"bid{tgt}"]
        when.loc[ok.index] = win
    return pd.DataFrame({"won": won, "paid": paid, "when": when})


def s_strat(d):
    header("STRATEGY: rolling-origin quantile bids. Train terms < t, test 2024-25 T1 to 2025-26 T2")
    u, base = build_universe(d)
    q = quantile_bids(u)
    print("test sections:", q.drop_duplicates(KEY).shape[0], q.drop_duplicates(KEY).tier.value_counts().to_dict())

    # Calibration of the simple rule
    q["avail"] = q.seats_open > 0
    rows = []
    for tgt in (50, 65, 80, 90):
        v = q[q.avail].copy()
        v["win"] = v[f"bid{tgt}"] >= v.price_needed
        rows.append(v.groupby(v.window_rank.map(WNAME)).win.mean().rename(f"won@{tgt}"))
    t = pd.concat(rows, axis=1).reindex([WNAME[w] for w in LADDER])
    t.insert(0, "avail_rows", q[q.avail].groupby(q.window_rank.map(WNAME)).size())
    show(t, "calibration of ladder bids: promised vs actual win, visible-seat rows, test terms")

    # Deal card: by tier and window
    rows = []
    for (tier, wr), s in q.groupby(["tier", "window_rank"], observed=True):
        a = s[s.avail]
        if len(a) < 15:
            continue
        w80 = a.bid80 >= a.price_needed
        w50 = a.bid50 >= a.price_needed
        rows.append(dict(tier=tier, win=WNAME[wr], rows=len(s), seat_visible=len(a) / len(s), fill=a.filled.mean(), need_med=a.price_needed.median(), need_p80=a.price_needed.quantile(.8),
                         bid50=a.bid50.mean(), won50=w50.mean(), bid80=a.bid80.mean(), won80=w80.mean(), paid80=a.bid80[w80].mean(), over80=(a.bid80 - a.price_needed)[w80].mean()))
    card = pd.DataFrame(rows).set_index(["tier", "win"])
    show(card, "deal card by ex-ante tier and window (visible seats)")

    # Ladders
    pol = {
        "R1W1 q90, hold q90": [(w, 90) for w in LADDER],
        "R1W1 q80, hold q80": [(w, 80) for w in LADDER],
        "R1W1 q50, then q80": [(11, 50)] + [(w, 80) for w in LADDER[1:]],
        "R1W1 q30, then q80": [(11, 30)] + [(w, 80) for w in LADDER[1:]],
        "R1W1 q50, 1AW1 q65, then q90": [(11, 50), (21, 65)] + [(w, 90) for w in LADDER[2:]],
        "Skip R1W1: 1AW1 q80 on": [(w, 80) for w in LADDER[1:]],
        "Skip to 1AW1 q90 on": [(w, 90) for w in LADDER[1:]],
        "Skip to 1BW1 q80 on": [(w, 80) for w in LADDER[4:]],
        "Skip to R2W1 q80 on": [(w, 80) for w in LADDER[6:]],
        "Skip to R2W1 q90 on": [(w, 90) for w in LADDER[6:]],
        "Skip to 2AW1 q80 on": [(w, 80) for w in LADDER[9:]],
    }
    tiers = base[["term", "course", "section", "tier", "r1class", "t2"]]
    tiers = q.drop_duplicates(KEY).set_index(KEY)[["tier", "r1class"]]
    res = []
    store = {}
    for name, p in pol.items():
        for vis, lab in [(True, "visible"), (False, "late")]:
            o = run_policy(q, p, visible=vis).join(tiers)
            store[(name, lab)] = o
            for tier, s in list(o.groupby("tier", observed=True)) + [("ALL", o)]:
                res.append(dict(policy=name, view=lab, tier=tier, n=len(s), win=s.won.mean(), paid=s.paid.mean(), win_by_1B=(s.when <= 32).mean(), win_by_R2=(s.when <= 63).mean(),
                                exp_spend=s.paid.fillna(0).mean()))
    res = pd.DataFrame(res)
    show(res[res.view == "visible"].set_index(["tier", "policy"]).drop(columns="view").sort_index(level=0, sort_remaining=False), "ladder outcomes, seats visible at open")
    show(res[(res.view == "late") & res.tier.isin(["hot", "warm", "ALL"])].set_index(["tier", "policy"]).drop(columns="view").sort_index(level=0, sort_remaining=False), "ladder outcomes, optimistic view (student also sees in-window drops)")

    # Paired bootstrap by course on the key comparisons, by tier
    cmp_pairs = [("R1W1 q50, then q80", "R1W1 q90, hold q90"), ("R1W1 q50, then q80", "R1W1 q80, hold q80"), ("R1W1 q30, then q80", "R1W1 q80, hold q80"),
                 ("Skip R1W1: 1AW1 q80 on", "R1W1 q80, hold q80"), ("Skip to R2W1 q80 on", "R1W1 q80, hold q80"), ("Skip to 2AW1 q80 on", "R1W1 q80, hold q80")]
    rows = []
    for a, b in cmp_pairs:
        oa, ob = store[(a, "visible")], store[(b, "visible")]
        j = oa.join(ob, suffixes=("", "_b")).reset_index()
        j = j.assign(d_paid=j.paid - j.paid_b, d_win=j.won.astype(float) - j.won_b.astype(float), d_by1b=(j.when <= 32).astype(float) - (j.when_b <= 32).astype(float))
        for tier, s in j.groupby("tier", observed=True):
            both = s[s.won & s.won_b]
            gr = list(s.groupby("course", sort=False).indices.values())
            boots_p, boots_w = [], []
            for _ in range(300):
                idx = np.concatenate([gr[i] for i in RNG.integers(0, len(gr), len(gr))])
                f = s.iloc[idx]
                f2 = f[f.won & f.won_b]
                boots_p.append(f2.d_paid.mean())
                boots_w.append(f.d_win.mean())
            rows.append(dict(a=a, b=b, tier=tier, n=len(s), both_won=len(both), d_paid_bothwon=both.d_paid.mean(), se_paid=np.nanstd(boots_p), d_win=s.d_win.mean(), se_win=np.std(boots_w), d_win_by1B=s.d_by1b.mean()))
    show(pd.DataFrame(rows).set_index(["a", "b", "tier"]), "paired comparisons, a minus b, cluster bootstrap by course")

    # Per-term stability of the main comparison
    a = store[("R1W1 q50, then q80", "visible")]
    b = store[("R1W1 q90, hold q90", "visible")]
    c = store[("Skip R1W1: 1AW1 q80 on", "visible")]
    o = pd.DataFrame({"tier": a.tier, "paid_ladder": a.paid, "paid_q90": b.paid, "paid_skip": c.paid, "won_ladder": a.won, "won_q90": b.won, "won_skip": c.won}).reset_index()
    show(o.groupby(["tier", "term"], observed=True).agg(n=("won_ladder", "size"), won_ladder=("won_ladder", "mean"), paid_ladder=("paid_ladder", "mean"), won_q90=("won_q90", "mean"), paid_q90=("paid_q90", "mean"), won_skip=("won_skip", "mean"), paid_skip=("paid_skip", "mean")), "per-term stability")

    # Hot tier that actually filled in R1W1: did waiting backfire?
    k = pd.DataFrame({"tier": a.tier, "r1class": a.r1class})
    for nm in ("R1W1 q80, hold q80", "Skip R1W1: 1AW1 q80 on", "Skip to R2W1 q80 on", "Skip to 2AW1 q80 on"):
        o = store[(nm, "visible")]
        k[nm + " win"] = o.won
        k[nm + " paid"] = o.paid
    show(k.groupby("r1class").mean(numeric_only=True), "ladders by what actually happened in R1W1 (ex post grouping, diagnostic only)")

    # Near-the-min: margin of safety by window and tier
    rows = []
    for (tier, wr), s in q[q.avail].groupby(["tier", "window_rank"], observed=True):
        if wr not in (11, 21, 22, 31, 61, 63, 71) or len(s) < 20:
            continue
        p = s[s.filled]
        rows.append(dict(tier=tier, win=WNAME[wr], rows=len(s), fill=s.filled.mean(), clear_q50=p.min_bid.median(), clear_q10=p.min_bid.quantile(.1), clear_q90=p.min_bid.quantile(.9),
                         cv=(np.log(p.min_bid).std()), bid50=s.bid50.mean(), bid80=s.bid80.mean(), bid90=s.bid90.mean(), step_50_80=(s.bid80 - s.bid50).mean(), won50=(s.bid50 >= s.price_needed).mean(),
                         won80=(s.bid80 >= s.price_needed).mean(), won90=(s.bid90 >= s.price_needed).mean()))
    show(pd.DataFrame(rows).set_index(["tier", "win"]), "near-the-min margin table")

    # Possible min and median: out-of-time ratio ranges
    r = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof]
    rows = []
    h = r.merge(history_table(d)[["term_seq", "pair", "hist_med", "hist_clear", "hist_fill"]], on=["term_seq", "pair"], how="inner")
    h = add_tier(h)
    h = h[h.term_seq.isin(TEST_TERMS)]
    for tier, s in h.groupby("tier", observed=True):
        rm = (s.median_bid / s.hist_med).dropna()
        f = s[s.filled & s.hist_clear.notna()]
        rc = f.min_bid / f.hist_clear
        rows.append(dict(tier=tier, n=len(s), fill=s.filled.mean(), med_ratio_p10=rm.quantile(.1), med_ratio_p50=rm.median(), med_ratio_p90=rm.quantile(.9), n_clear=len(f), clear_ratio_p10=rc.quantile(.1), clear_ratio_p50=rc.median(), clear_ratio_p90=rc.quantile(.9)))
    show(pd.DataFrame(rows).set_index("tier"), "R1W1: this term vs last same-type term, ratio ranges, test terms (no fitting)")

    # Wasted e$ at R1W1 on sections that did not fill
    x = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.had_bids & d.seats_left]
    wn = (x.seats - x.after_vacancy).clip(lower=0)
    print("R1W1 unfilled sections with bids: n %d, seats won %d, median of median bid %.2f; est. overpayment above e$10 per seat %.2f; total share of R1W1 spend %.3f" % (
        len(x), wn.sum(), x.median_bid.median(), ((x.median_bid - 10) * wn).sum() / wn.sum(),
        ((x.median_bid - 10) * wn).sum() / (((d[(d.window_rank == R1W1) & d.in_model & d.had_bids].seats - d[(d.window_rank == R1W1) & d.in_model & d.had_bids].after_vacancy).clip(lower=0) * d[(d.window_rank == R1W1) & d.in_model & d.had_bids].median_bid).sum())))

    # Sibling flexibility: student wants the prof, not the section. Same ladder, cheapest visible sibling.
    sib = q[q.pair.notna() & ~q.pair.str.endswith("| ?")].copy()
    sib["gcount"] = sib.groupby(["term", "pair"]).section.transform("nunique")
    sib = sib[sib.gcount >= 2]
    fixed = run_policy(sib, [(11, 50)] + [(w, 80) for w in LADDER[1:]]).join(tiers)
    won = {}
    paid = {}
    groups = sib.groupby(["term", "pair"])
    # group ladder
    sib2 = sib[sib.seats_open > 0]
    done = set()
    results = []
    for wr, tgt in [(11, 50)] + [(w, 80) for w in LADDER[1:]]:
        f = sib2[(sib2.window_rank == wr)].copy()
        f["b"] = f[f"bid{tgt}"]
        idx = f.groupby(["term", "pair"]).b.idxmin()
        c_ = f.loc[idx]
        for row in c_.itertuples():
            g = (row.term, row.pair)
            if g in done:
                continue
            if row.b >= row.price_needed:
                done.add(g)
                results.append(dict(term=row.term, pair=row.pair, paid=row.b, tier=row.tier, when=wr))
    g = pd.DataFrame(results)
    ng = sib.drop_duplicates(["term", "pair"]).groupby("tier", observed=True).size()
    fx = fixed.reset_index()
    fx["pair"] = fx.term.astype(str)
    show(pd.DataFrame({"groups": ng, "flex_win": g.groupby("tier", observed=True).size() / ng, "flex_paid": g.groupby("tier", observed=True).paid.mean(), "fixed_section_win": fixed.groupby("tier", observed=True).won.mean(), "fixed_section_paid": fixed.groupby("tier", observed=True).paid.mean()}), "flexible on section, same prof, vs fixed section (ladder R1W1 q50 then q80)")


# ---------------------------------------------------------------------------
# Public-anchor test: do bidders copy published numbers?
# ---------------------------------------------------------------------------
def s_anchor(d):
    header("PUBLIC ANCHORS: is the clearing price an exact copy of a published number?")
    m = d[d.window_rank.isin(REG_RANKS) & d.regular_term & d.had_bids & (d.min_bid > 10.5)].copy()
    m["w"] = m.seats - m.after_vacancy
    pub = {}
    cols = m[["term_seq", "t2", "course", "section", "pair", "window_rank", "min_bid", "median_bid"]].itertuples(index=False)
    sec = {}
    course = {}
    pairs = {}
    for r in cols:
        sec.setdefault((r.term_seq, r.course, r.section), []).append((r.window_rank, r.min_bid, r.median_bid))
        course.setdefault((r.term_seq, r.course), []).append((r.window_rank, r.min_bid, r.median_bid))
        pairs.setdefault((r.term_seq, r.pair), []).append((r.window_rank, r.min_bid, r.median_bid))

    def sets(r):
        same = {v for wr, a, b in sec.get((r.term_seq, r.course, r.section), []) if wr < r.window_rank for v in (a, b)}
        crs = {v for wr, a, b in course.get((r.term_seq, r.course), []) if wr < r.window_rank for v in (a, b)}
        last = set()
        for lag in (1, 2):
            last |= {v for wr, a, b in pairs.get((r.term_seq - lag, r.pair), []) for v in (a, b)}
        return same, crs, last

    rows = []
    for r in m[m.w >= 1].itertuples(index=False):
        s, c, l = sets(r)
        rows.append((len(s), len(c), len(l)))
    # Evaluate exact and +0.01 hits, then a placebo that moves the price inside its window group and e$2 band.
    m = m[m.w >= 1].reset_index(drop=True)
    m["band"] = np.floor(m.min_bid / 2) * 2
    m["tie"] = (m.min_bid == m.median_bid) & (m.w >= 2)
    set_s, set_c, set_l = [], [], []
    for r in m.itertuples(index=False):
        s, c, l = sets(r)
        set_s.append(s)
        set_c.append(c)
        set_l.append(l)

    def hit(prices, sets_, eps):
        out = np.zeros(len(prices), bool)
        for i, (p, st) in enumerate(zip(prices, sets_)):
            if not st:
                continue
            for e in eps:
                if round(p - e, 2) in st:
                    out[i] = True
                    break
        return out

    prices = m.min_bid.values
    res = []
    for name, st in [("same section, earlier windows this term", set_s), ("same course, earlier windows this term", set_c), ("same pair, last two terms", set_l)]:
        for lab, eps in [("exact", (0,)), ("+0.01", (.01,)), ("exact or +0.01..+0.05", (0, .01, .02, .03, .04, .05))]:
            obs = hit(prices, st, eps)
            nul = []
            for _ in range(20):
                perm = m.groupby(["window_group", "band"]).min_bid.transform(lambda v: RNG.permutation(v.values)).values
                nul.append(hit(perm, st, eps))
            nul = np.array(nul).mean(axis=0)
            rows_ = {"anchor": name, "match": lab, "all_obs": obs.mean(), "all_placebo": nul.mean()}
            for kname, mask in [("tied", m.tie.values), ("untied_k2_3", (~m.tie.values) & m.w.isin([2, 3]).values), ("single_winner", (m.w == 1).values), ("filled", m.filled.values)]:
                rows_[kname + "_obs"] = obs[mask].mean()
                rows_[kname + "_plc"] = nul[mask].mean()
            res.append(rows_)
    show(pd.DataFrame(res).set_index(["anchor", "match"]), "share of Min Bids that copy a published number")
    print("rows", len(m), "tied", int(m.tie.sum()))
    print("share of rows with empty anchor sets:", round(np.mean([not x for x in set_s]), 3), round(np.mean([not x for x in set_c]), 3), round(np.mean([not x for x in set_l]), 3))


# ---------------------------------------------------------------------------
# Strategy, second pass: denominators, near-min margins, sensitivity, segments
# ---------------------------------------------------------------------------
def s_strat2(d):
    header("STRATEGY 2: margins, sensitivity, segments")
    u, base = build_universe(d)
    q = quantile_bids(u)
    sect = q.drop_duplicates(KEY).set_index(KEY)[["tier", "r1class", "pair", "t2"]]
    n_tier = sect.groupby("tier", observed=True).size()
    q["avail"] = q.seats_open > 0

    # (1) seat availability per section, proper denominator
    t = q[q.avail].groupby(["tier", "window_rank"], observed=True).size().unstack().div(n_tier, axis=0)
    t.columns = [WNAME[c] for c in t.columns]
    show(t, "P(a seat is visible at open | section), by tier, test terms")
    t = q[q.seats > 0].groupby(["tier", "window_rank"], observed=True).size().unstack().div(n_tier, axis=0)
    t.columns = [WNAME[c] for c in t.columns]
    show(t, "P(seats > 0 before process | section), by tier, test terms")
    rc = sect.groupby("r1class").size()
    t = q[q.avail].groupby(["r1class", "window_rank"]).size().unstack().div(rc, axis=0)
    t.columns = [WNAME[c] for c in t.columns]
    show(t, "P(a seat is visible at open | section), by what happened in R1W1")

    # (2) ladders by ex-post R1W1 outcome, including low starts
    pol = {
        "A R1W1 q90": [(w, 90) for w in LADDER],
        "B R1W1 q80": [(w, 80) for w in LADDER],
        "C R1W1 q50 then q80": [(11, 50)] + [(w, 80) for w in LADDER[1:]],
        "D R1W1 q30 then q80": [(11, 30)] + [(w, 80) for w in LADDER[1:]],
        "E skip to 1AW1 q80": [(w, 80) for w in LADDER[1:]],
        "F skip to 1BW1 q80": [(w, 80) for w in LADDER[4:]],
        "G skip to R2W1 q80": [(w, 80) for w in LADDER[6:]],
        "H skip to 2AW1 q80": [(w, 80) for w in LADDER[9:]],
    }
    rows = []
    store = {}
    for name, p in pol.items():
        o = run_policy(q, p).join(sect)
        store[name] = o
        for by in ("r1class", "tier"):
            for g, s in o.groupby(by, observed=True):
                rows.append(dict(by=by, group=g, policy=name, n=len(s), win=s.won.mean(), paid=s.paid.mean(), spend=s.paid.fillna(0).mean(), by1B=(s.when <= 32).mean()))
    r = pd.DataFrame(rows)
    show(r[r.by == "r1class"].set_index(["group", "policy"]).drop(columns="by"), "ladders by actual R1W1 outcome (ex post, diagnostic)")
    r1b = q[q.window_rank == R1W1]
    show(r1b.groupby("tier", observed=True).agg(bid30=("bid30", "mean"), won30=("bid30", lambda s: (s >= r1b.loc[s.index, "price_needed"]).mean()), bid50=("bid50", "mean"), won50=("bid50", lambda s: (s >= r1b.loc[s.index, "price_needed"]).mean()),
                                                bid80=("bid80", "mean"), won80=("bid80", lambda s: (s >= r1b.loc[s.index, "price_needed"]).mean()), bid90=("bid90", "mean"), won90=("bid90", lambda s: (s >= r1b.loc[s.index, "price_needed"]).mean())), "R1W1 bid levels by tier")

    # (3) break-even value of the section: V at which waiting equals the ladder
    rows = []
    t2 = r[r.by == "tier"].set_index(["group", "policy"])
    for tier in TIER_ORDER:
        base_p = t2.loc[(tier, "D R1W1 q30 then q80")]
        for alt in ("E skip to 1AW1 q80", "F skip to 1BW1 q80", "G skip to R2W1 q80", "H skip to 2AW1 q80"):
            a = t2.loc[(tier, alt)]
            dw = base_p.win - a.win
            ds = base_p.spend - a.spend
            rows.append(dict(tier=tier, alternative=alt, win_lost=dw, spend_saved=ds, breakeven_value=ds / dw if dw > 0 else np.nan))
    show(pd.DataFrame(rows).set_index(["tier", "alternative"]), "waiting vs ladder D: section value below which waiting is the better deal")

    # (4) strict visibility: only seats left after the previous window count at open
    u2 = u.copy()
    u2["seats_open"] = np.where(u2.window_rank == R1W1, u2.seats, u2.prev_after.clip(lower=0))
    q2 = quantile_bids(u2)
    rows = []
    for name, p in pol.items():
        o = run_policy(q2, p).join(sect)
        for g, s in list(o.groupby("tier", observed=True)) + [("ALL", o)]:
            rows.append(dict(tier=g, policy=name, win=s.won.mean(), paid=s.paid.mean(), by1B=(s.when <= 32).mean()))
    show(pd.DataFrame(rows).set_index(["tier", "policy"]).sort_index(), "sensitivity: seats visible = previous After only (quota release unseen at open)")

    # (5) segments: core-like vs elective, big vs small class
    meta = d[(d.window_rank == R1W1) & d.in_model & d.regular_session].copy()
    meta["n_sec"] = meta.groupby(["term", "course"]).section.transform("size")
    meta = meta.set_index(KEY)[["n_sec", "seats"]]
    rows = []
    cc = store["C R1W1 q50 then q80"].join(meta)
    dd = store["D R1W1 q30 then q80"].join(meta)
    bb = store["B R1W1 q80"].join(meta)
    ee = store["E skip to 1AW1 q80"].join(meta)
    gg = store["G skip to R2W1 q80"].join(meta)
    for lab, mask in [("core-like (6+ sections)", bb.n_sec >= 6), ("elective-like (1-2 sections)", bb.n_sec <= 2), ("3-5 sections", bb.n_sec.between(3, 5)), ("seats 30+", bb.seats >= 30), ("seats 10-29", bb.seats.between(10, 29)), ("seats <10", bb.seats < 10)]:
        for tier in ("hot", "warm"):
            m = mask & (bb.tier == tier)
            rows.append(dict(segment=lab, tier=tier, n=int(m.sum()), win_B=bb[m].won.mean(), paid_B=bb[m].paid.mean(), win_D=dd[m].won.mean(), paid_D=dd[m].paid.mean(), win_E=ee[m].won.mean(), paid_E=ee[m].paid.mean(), win_G=gg[m].won.mean(), paid_G=gg[m].paid.mean()))
    show(pd.DataFrame(rows).set_index(["segment", "tier"]), "ladder results by section type")

    # (6) near-min at R1W1: bid last same-type term's clearing + margin
    r0 = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof]
    h = r0.merge(history_table(d)[["term_seq", "pair", "hist_med", "hist_clear", "hist_fill"]], on=["term_seq", "pair"], how="inner")
    h = add_tier(h)
    h = h[h.term_seq.isin(TEST_TERMS) & h.hist_clear.notna()]
    rows = []
    for tier, s in h.groupby("tier", observed=True):
        row = dict(tier=tier, n=len(s), fill=s.filled.mean())
        for m_ in (0, .05, .1, .2, .3, .5):
            b = np.maximum(10, s.hist_clear * (1 + m_))
            row[f"win+{int(m_ * 100)}%"] = (b >= s.price_needed).mean()
        row["bid+0%"] = s.hist_clear.mean()
        rows.append(row)
    show(pd.DataFrame(rows).set_index("tier"), "R1W1 near-min: bid last term's clearing plus margin, win rate (pairs that filled last term)")

    # (7) near-min at 1AW1: bid against this term's R1W1 result
    w = d[(d.window_rank == R1AW1) & d.in_model & d.regular_session & (d.seats_open > 0)].merge(r1w1_table(d), on=KEY)
    w = w[w.r1_med.notna() & w.term_seq.isin(TEST_TERMS)].copy()
    w["cl"] = np.select([w.r1_filled & (w.r1_med >= 40), w.r1_filled & (w.r1_med >= 25), w.r1_filled], ["filled, med 40+", "filled, med 25-40", "filled, med <25"], "not filled")
    w["sb"] = pd.cut(w.seats_open, [0, 2, 4, 1000], labels=["1-2", "3-4", "5+"])
    rows = []
    for (cl, sb), s in w.groupby(["cl", "sb"], observed=True):
        if len(s) < 15:
            continue
        row = dict(r1=cl, seats=sb, n=len(s), fill=s.filled.mean())
        rmin = s.r1_min
        for lab, b in [("r1_min", rmin), ("r1_med", s.r1_med), ("1.25med", 1.25 * s.r1_med), ("1.5med", 1.5 * s.r1_med), ("2med", 2 * s.r1_med)]:
            row["win@" + lab] = (np.maximum(10, b) >= s.price_needed).mean()
        row["r1_med_avg"] = s.r1_med.mean()
        rows.append(row)
    show(pd.DataFrame(rows).set_index(["r1", "seats"]), "1AW1 near-min: bid relative to this term's R1W1 result, win rate")

    # (8) ex post: how often a later seat beats the R1W1 min, for filled sections
    c = b4_cohort(d)
    c = c[c.term.isin(q.term.unique())]
    x = d[d.in_model & d.window_rank.isin(LADDER) & (d.window_rank > R1W1) & (d.seats_open > 0)].merge(c, on=KEY)
    x["cheaper"] = x.price_needed < x.r1_min
    x = x.sort_values(KEY + ["window_rank"])
    out = []
    for hi, lab in [(23, "by 1A end"), (32, "by 1B end"), (63, "by R2 end"), (73, "by 2A end")]:
        y = x[x.window_rank <= hi].groupby(KEY).cheaper.max()
        y = y.reindex(c.set_index(KEY).index).fillna(False).astype(bool)
        z = c.set_index(KEY).assign(y=y)
        out.append(pd.Series(z.groupby("ptier", observed=True).y.mean(), name=lab))
    show(pd.concat(out, axis=1), "R1W1-filled sections: P(some visible later window clears below the R1W1 min), foresight bound")

    # (9) tick value
    f = d[d.in_model & d.filled & (d.min_bid > 10.5)]
    bl = f.min_bid
    lo = bl[(bl >= 20) & (bl < 60)]
    cents = ((lo * 100).round().astype(int) % 100)
    dens = {f".{c:02d}": round((cents == c).mean(), 3) for c in (0, 1, 88, 89, 99)}
    print("\nShare of clearing prices e$20-60 on key ticks:", dens, " | any of these five:", round(cents.isin([0, 1, 88, 89, 99]).mean(), 3))
    print("Expected win gain from bidding X.02 rather than X.00 per pp of win chance per e$:", round((cents.isin([0, 1])).mean(), 3))


# ---------------------------------------------------------------------------
# Strategy, third pass: section types a student can name before R1W1
# ---------------------------------------------------------------------------
def s_strat3(d):
    header("STRATEGY 3: ex-ante section types and a switch rule")
    u, base = build_universe(d)
    q = quantile_bids(u)
    sect = q.drop_duplicates(KEY).set_index(KEY)[["tier", "r1class", "hist_fill", "hist_med", "hist_clear", "r1_filled"]]
    t = np.select(
        [sect.tier.eq("hot") & (sect.hist_fill >= .999), sect.tier.eq("hot"), sect.tier.eq("warm") & (sect.hist_fill >= .999), sect.tier.eq("warm"), sect.tier.eq("mild"), sect.tier.eq("cold")],
        ["1 hot, all filled last term", "2 hot, part filled", "3 warm, all filled", "4 warm, part filled", "5 mild", "6 cold"], "7 no history")
    sect["stype"] = t
    pol = {
        "B": [(w, 80) for w in LADDER],
        "A": [(w, 90) for w in LADDER],
        "C": [(11, 50)] + [(w, 80) for w in LADDER[1:]],
        "D": [(11, 30)] + [(w, 80) for w in LADDER[1:]],
        "E": [(w, 80) for w in LADDER[1:]],
        "F": [(w, 80) for w in LADDER[4:]],
        "G": [(w, 80) for w in LADDER[6:]],
        "H": [(w, 80) for w in LADDER[9:]],
    }
    runs = {k: run_policy(q, p).join(sect) for k, p in pol.items()}
    rows = []
    for st, s in sect.groupby("stype"):
        row = dict(type=st, n=len(s), fill=s.r1_filled.mean())
        for k in pol:
            o = runs[k].loc[s.index]
            row[k + "_win"] = o.won.mean()
            row[k + "_paid"] = o.paid.mean()
        rows.append(row)
    show(pd.DataFrame(rows).set_index("type"), "ladders by ex-ante type (win and mean paid). B=R1W1 q80 held, A=q90, C/D=low R1W1 start then q80, E/F/G/H=first bid at 1AW1/1BW1/R2W1/2AW1")

    # Paired D minus B and A minus B by type with cluster bootstrap on course
    out = []
    for a, b in [("D", "B"), ("C", "B"), ("D", "A"), ("G", "D"), ("H", "D")]:
        j = runs[a].join(runs[b][["won", "paid"]], suffixes=("", "_b")).reset_index()
        j["stype"] = sect.stype.reindex(pd.MultiIndex.from_frame(j[KEY])).values
        for st, s in j.groupby("stype"):
            gr = list(s.groupby("course", sort=False).indices.values())
            bp, bw, bs = [], [], []
            for _ in range(300):
                idx = np.concatenate([gr[i] for i in RNG.integers(0, len(gr), len(gr))])
                f = s.iloc[idx]
                both = f[f.won & f.won_b]
                bp.append((both.paid - both.paid_b).mean())
                bw.append(f.won.mean() - f.won_b.mean())
                bs.append(f.paid.fillna(0).mean() - f.paid_b.fillna(0).mean())
            both = s[s.won & s.won_b]
            out.append(dict(cmp=f"{a}-{b}", type=st, n=len(s), d_paid_both=(both.paid - both.paid_b).mean(), se=np.nanstd(bp), d_win=s.won.mean() - s.won_b.mean(), se_win=np.std(bw), d_spend=s.paid.fillna(0).mean() - s.paid_b.fillna(0).mean(), se_spend=np.std(bs)))
    show(pd.DataFrame(out).set_index(["cmp", "type"]), "paired differences")

    # Switch rule fixed in advance: high start only for type 1 and 3, low start otherwise
    high = sect.stype.str[0].isin(["1", "3"])
    A, B, D = runs["A"], runs["B"], runs["D"]
    won = D.won.where(~high, B.won)
    paid = D.paid.where(~high, B.paid)
    rule = pd.DataFrame({"won": won, "paid": paid, "tier": sect.tier})
    rows = []
    for g, s in list(rule.groupby("tier", observed=True)) + [("ALL", rule)]:
        idx = s.index
        rows.append(dict(tier=g, n=len(s), rule_win=s.won.mean(), rule_paid=s.paid.mean(), rule_spend=s.paid.fillna(0).mean(), B_win=B.loc[idx].won.mean(), B_paid=B.loc[idx].paid.mean(), B_spend=B.loc[idx].paid.fillna(0).mean(), D_win=D.loc[idx].won.mean(), D_paid=D.loc[idx].paid.mean(), D_spend=D.loc[idx].paid.fillna(0).mean()))
    show(pd.DataFrame(rows).set_index("tier"), "switch rule vs always-high and always-low")

    # Near-min at R1W1 by type
    r0 = d[(d.window_rank == R1W1) & d.in_model & d.regular_session & d.has_prof]
    h = r0.merge(history_table(d)[["term_seq", "pair", "hist_med", "hist_clear", "hist_fill"]], on=["term_seq", "pair"], how="inner")
    h = add_tier(h)
    h = h[h.term_seq.isin(TEST_TERMS) & h.hist_clear.notna()]
    h["all_f"] = h.hist_fill >= .999
    rows = []
    for (tier, af), s in h.groupby(["tier", "all_f"], observed=True):
        row = dict(tier=tier, all_filled=af, n=len(s), fill=s.filled.mean(), clear_last=s.hist_clear.mean())
        for m_ in (0, .1, .2, .3, .5):
            row[f"win+{int(m_ * 100)}%"] = (np.maximum(10, s.hist_clear * (1 + m_)) >= s.price_needed).mean()
        row["win@lastmed"] = (s.hist_med >= s.price_needed).mean()
        rows.append(row)
    show(pd.DataFrame(rows).set_index(["tier", "all_filled"]), "R1W1 near-min by whether all the pair's sections filled last term")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    wanted = sys.argv[1:] or ["panel", "b1", "b2", "b3", "b4", "b4x", "b5", "b5x", "anchor", "b6", "digits", "strat", "strat2", "strat3"]
    panel = load_panel()
    for name in wanted:
        globals()[f"s_{name}"](panel)
