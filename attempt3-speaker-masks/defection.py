import duckdb, sys, csv, statistics as st
V, C = sys.argv[1], sys.argv[2]
con = duckdb.connect()
con.execute(f"""CREATE TABLE v AS SELECT congress::INT congress, chamber, rollnumber::INT rollnumber, icpsr::BIGINT icpsr, cast_code::INT cast_code
  FROM read_csv('{V}/*_votes.csv', union_by_name=true, auto_detect=true, all_varchar=true) WHERE cast_code::INT BETWEEN 1 AND 6""")
con.execute(f"""CREATE TABLE m AS SELECT DISTINCT congress, chamber, icpsr::BIGINT icpsr, CASE WHEN party_code=200 THEN 'R' WHEN party_code IN (100,328) THEN 'D' ELSE 'O' END p
  FROM read_csv_auto('{V}/members.csv') WHERE congress BETWEEN 104 AND 118 AND chamber IN ('House','Senate')""")
con.execute("CREATE TABLE x AS SELECT v.*, m.p, (cast_code<=3)::int yea FROM v JOIN m USING (congress, chamber, icpsr) WHERE m.p IN ('D','R')")
con.execute("CREATE TABLE pm AS SELECT congress, chamber, rollnumber, p, avg(yea) > 0.5 maj FROM x GROUP BY ALL")
con.execute("""CREATE TABLE uv AS SELECT a.congress, a.chamber, a.rollnumber FROM pm a JOIN pm b USING (congress, chamber, rollnumber)
  WHERE a.p='D' AND b.p='R' AND a.maj <> b.maj""")
con.execute("""CREATE TABLE d AS SELECT x.icpsr, count(*) n, avg(((x.yea=1) <> pm.maj)::int) defect FROM x JOIN uv USING (congress, chamber, rollnumber)
  JOIN pm ON pm.congress=x.congress AND pm.chamber=x.chamber AND pm.rollnumber=x.rollnumber AND pm.p=x.p GROUP BY x.icpsr""")
print("unity roll calls:", con.execute("select count(*) from uv").fetchone()[0], "| members scored:", con.execute("select count(*) from d").fetchone()[0])
rows = list(csv.DictReader(open(f"{C}/members.csv")))
dd = {int(i): (n, r) for i, n, r in con.execute("select icpsr, n, defect from d").fetchall()}
tr = set(open(f"{C}/split_train.txt").read().split()); he = set(open(f"{C}/split_heldout.txt").read().split())
out = []
for rank, r in enumerate(rows):
    try: i = int(float(r['icpsr']))
    except ValueError: i = None
    n, df = dd.get(i, (0, None))
    out.append(dict(rank=rank, bioguide=r['bioguide'], name=r['name'], party=r['party'], chamber=r['chamber'],
                    clean_words=int(r['clean_words']), unity_votes=n, defect=df,
                    sel='train' if r['bioguide'] in tr else 'held' if r['bioguide'] in he else ''))
with open(f"{C}/defection.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
def q(xs, p): xs = sorted(xs); return xs[int(p * (len(xs) - 1))]
elig = [o for o in out if o['clean_words'] >= 330_000 and o['defect'] is not None and o['unity_votes'] >= 200]
cur = [o for o in out if o['sel'] and o['defect'] is not None]
print(f"eligible (>=0.33M clean words, >=200 unity votes): {len(elig)}; current 200 with scores: {len(cur)}")
for lab, s in [("eligible", elig), ("current 200", cur)]:
    ds = [o['defect'] for o in s]
    print(f"{lab:12s} defection median {st.median(ds):.3f}  p75 {q(ds,.75):.3f}  p90 {q(ds,.9):.3f}  n>=10% {sum(x>=.10 for x in ds)}  n>=15% {sum(x>=.15 for x in ds)}")
print("\nmost independent eligible members (defection rate on party-unity votes):")
for o in sorted(elig, key=lambda o: -o['defect'])[:25]:
    print(f"  {o['defect']:.3f} {o['name'][:24]:24s} {o['party'][:3]} {o['chamber'][:3]} words {o['clean_words']/1e6:.2f}M  {o['sel']}")
print("\ncurrent selection without a score:", [o['name'] for o in out if o['sel'] and o['defect'] is None])
