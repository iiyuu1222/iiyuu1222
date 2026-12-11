# -*- coding: utf-8 -*-
"""
Task 9: does the packet reception (missing RSSI) change with people?  (RSSI sheet only)

Reception = share of the 36-s samples in which a link has an RSSI value. All 212 links are used here, also the 89 weak links
(present in < 90 % of the samples) that t1-t8 leave out.

Outputs: t9_reception_by_category.csv, t9_reception_by_day.csv, t9_reception_links.csv
"""
from common import *


def main():
    t, Xall = load_rssi()
    X, av = select_links(Xall)
    cat = category(t); day = np.asarray(pd.DatetimeIndex(t).strftime("%Y-%m-%d"))
    rec = Xall.notna()
    weak = av.index[av < MIN_AVAIL]
    rows = []
    for c in CATS:
        m = cat == c
        rows.append({"category": c, "samples": int(m.sum()), "reception_all_212": rec[m].values.mean(),
                     "reception_123_used": rec.loc[m, X.columns].values.mean(), "reception_89_weak": rec.loc[m, weak].values.mean()})
    C = pd.DataFrame(rows)
    C.round(4).to_csv(os.path.join(HERE, "t9_reception_by_category.csv"), index=False)
    D = pd.DataFrame([{"day": d, "reception_all_212": rec[day == d].values.mean(), "reception_123_used": rec.loc[day == d, X.columns].values.mean(),
                       "reception_89_weak": rec.loc[day == d, weak].values.mean()} for d in WEEKEND + HOLIDAY + WEEKDAY])
    D.round(4).to_csv(os.path.join(HERE, "t9_reception_by_day.csv"), index=False)
    wd, we, ni = cat == "weekday_day", cat == "weekend_day", cat == "night"
    L = pd.DataFrame({"link": Xall.columns, "availability": av.values, "used_in_t1_t8": av.values >= MIN_AVAIL,
                      "reception_weekday_day": rec[wd].mean().values, "reception_weekend_day": rec[we].mean().values,
                      "reception_night": rec[ni].mean().values})
    L["change_weekday_minus_weekend"] = L.reception_weekday_day - L.reception_weekend_day
    L.sort_values("change_weekday_minus_weekend").round(4).to_csv(os.path.join(HERE, "t9_reception_links.csv"), index=False)
    pd.set_option("display.width", 200)
    print(C.round(4).to_string(index=False)); print(D.round(4).to_string(index=False))
    ch = L.change_weekday_minus_weekend
    print(f"\nlinks with reception lower on weekday daytime by >= 5 points: {(ch <= -0.05).sum()} "
          f"(of them weak links: {((ch <= -0.05) & ~L.used_in_t1_t8).sum()}); higher by >= 5 points: {(ch >= 0.05).sum()}")
    print(L.sort_values("change_weekday_minus_weekend").head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
