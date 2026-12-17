"""
Solar AI v2 - website verifier. Open this file in IDLE and press F5 (Run Module).
Needs only the Python standard library. Keep it next to index.html and the data/ folder.

What it does
  1. Checks that every file the website needs exists and is valid.
  2. Re-implements the website's algorithm in plain Python (windowing, 48 features, XGBoost
     trees from model.json) and compares it with the notebook's own predictions in selftest.json.
  3. Starts a local web server and opens the site in your browser. The page runs the same check
     itself and shows a green "Matches the notebook model" badge.
"""
import json, math, os, struct, sys, threading, http.server, socketserver, urllib.request, webbrowser, csv

def find_site():
    """Find the folder that holds index.html + data/, wherever this script was saved."""
    me = os.path.dirname(os.path.abspath(__file__))
    home = os.path.expanduser("~")
    starts = [me, os.getcwd(), os.path.join(home, "Downloads"), os.path.join(home, "Desktop"), os.path.join(home, "Documents")]
    for base in starts:                      # the folder itself, or a solar-ai / solar-ai-* folder inside it
        cands = [base, os.path.join(base, "solar-ai"), os.path.join(base, "solar-ai", "solar-ai")]
        try: cands += [os.path.join(base, d) for d in os.listdir(base) if d.lower().startswith("solar")]
        except OSError: pass
        for c in cands:
            if os.path.exists(os.path.join(c, "index.html")) and os.path.isdir(os.path.join(c, "data")): return c
    print("Could not find index.html automatically. Choose the folder that contains index.html and data/ ...")
    try:
        import tkinter; from tkinter import filedialog
        root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
        c = filedialog.askdirectory(title="Select the solar-ai folder (contains index.html and data/)"); root.destroy()
    except Exception:
        c = input("Paste the full path of the solar-ai folder: ").strip().strip('"')
    return c or me

HERE = find_site()
D = os.path.join(HERE, "data")
print("Using site folder:", HERE)
problems = []
def ok(msg): print("  PASS ", msg)
def bad(msg): print("  FAIL ", msg); problems.append(msg)
f32 = lambda v: struct.unpack("f", struct.pack("f", v))[0]

print("1. Files")
for name in ["index.html", "js/engine.js", "js/app.js", "js/charts.js", "js/report.js", "lib/jspdf.umd.min.js",
             "data/model.json", "data/meta.json", "data/sample.csv", "data/selftest.json", "data/physics.json", "data/anomaly.json"]:
    p = os.path.join(HERE, *name.split("/"))
    ok(f"{name} ({os.path.getsize(p)/1024:.0f} KB)") if os.path.exists(p) else bad(f"{name} is missing")
if problems:
    print("\nThis folder is missing files. Unzip solar-ai.zip fully and keep index.html and the data folder together, then run again."); sys.exit(1)

model = json.load(open(os.path.join(D, "model.json")))
meta = json.load(open(os.path.join(D, "meta.json")))
test = json.load(open(os.path.join(D, "selftest.json")))
html = open(os.path.join(HERE, "index.html"), encoding="utf-8").read() + open(os.path.join(HERE, "js", "app.js"), encoding="utf-8").read()
for ref in ["model.json", "meta.json", "sample.csv", "selftest.json", "physics.json", "anomaly.json"]:
    ok(f"website loads data/{ref}") if ("data/" in html and ref in html) else bad(f"website does not reference {ref}")
ok(f"model: {len(model['T'])} trees, {model['n']} classes, {len(meta['feature_columns'])} features")

print("\n2. Pure-Python re-run of the website's algorithm on data/sample.csv")
SIG = ["vdc1","vdc2","idc1","idc2","irr","pvt","pdc1","pdc2","pdc_total","vdc_diff","idc_diff","pdc_diff"]
rows = []
with open(os.path.join(D, "sample.csv")) as fh:
    for r in csv.DictReader(fh):
        v = [float(r[c]) for c in SIG[:6]]
        if all(math.isfinite(x) for x in v): rows.append(v)
S = [[] for _ in SIG]
for a, b, c, d, e, f in rows:
    for k, v in enumerate([a, b, c, d, e, f, a*c, b*d, a*c + b*d, a-b, c-d, a*c - b*d]): S[k].append(v)
W, ST = meta.get("window", 64), meta.get("step", 32)
FI = {n: i for i, n in enumerate(meta["feature_columns"])}
for t in model["T"]: t["c"] = [f32(v) for v in t["c"]]

def proba(x):
    m = list(model.get("b") or [0.0] * model["n"])
    for i, t in enumerate(model["T"]):
        k = 0
        while t["l"][k] >= 0:
            v = x[t["f"][k]]
            k = (t["l"][k] if t["d"][k] else t["r"][k]) if v != v else (t["l"][k] if v < t["c"][k] else t["r"][k])
        m[model["t"][i]] += t["c"][k]
    mx = max(m); ex = [math.exp(v - mx) for v in m]; s = sum(ex)
    return [v / s for v in ex]

preds, probs = [], []
for end in range(math.ceil((W - 1) / ST) * ST, len(rows), ST):
    x = [0.0] * len(FI)
    for k, name in enumerate(SIG):
        seg = S[k][end - W + 1:end + 1]
        mean = sum(seg) / W
        std = math.sqrt(sum((v - mean) ** 2 for v in seg) / (W - 1))
        x[FI[name + "_mean"]], x[FI[name + "_std"]] = f32(mean), f32(std)
        x[FI[name + "_min"]], x[FI[name + "_max"]] = f32(min(seg)), f32(max(seg))
    p = proba(x); probs.append(p); preds.append(p.index(max(p)))

n = len(test["pred"])
ok(f"{len(preds)} windows produced") if len(preds) == n else bad(f"window count {len(preds)} differs from notebook {n}")
same = sum(a == b for a, b in zip(preds, test["pred"]))
gap = max(abs(a - b) for pa, pb in zip(probs, test["proba"]) for a, b in zip(pa, pb))
(ok if same == n else bad)(f"{same}/{n} predicted classes match the notebook model")
(ok if gap < 1e-3 else bad)(f"largest probability difference: {gap:.2e}")
names = meta["labels"]
print("     classes in sample:", {names[str(k)]: preds.count(k) for k in sorted(set(preds))})

print("\n2b. Isolation Forest check (data/anomaly.json)")
an = json.load(open(os.path.join(D, "anomaly.json")))
def cpath(n): return 0 if n <= 1 else 1 if n == 2 else 2 * (math.log(n - 1) + 0.5772156649015329) - 2 * (n - 1) / n
def ascore(f):
    tot = 0
    for t in an["trees"]:
        k = d = 0
        while t["l"][k] >= 0:
            k = t["l"][k] if f32(f[t["f"][k]]) <= t["t"][k] else t["r"][k]; d += 1
        tot += d + cpath(t["n"][k])
    return 2 ** (-(tot / len(an["trees"])) / cpath(an["psi"]))
agap = max(abs(ascore(x) - s) for x, s in zip(an["selftest"]["x"], an["selftest"]["score"]))
(ok if agap < 1e-9 else bad)(f"anomaly scores match scikit-learn (gap {agap:.1e}), {len(an['trees'])} trees")

print("\n3. Local web server")
os.chdir(HERE)
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = socketserver.TCPServer(("127.0.0.1", 0), Quiet); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}/"
for path in ["", "js/engine.js", "data/model.json", "data/meta.json", "data/sample.csv", "data/selftest.json", "data/physics.json", "data/anomaly.json"]:
    try:
        r = urllib.request.urlopen(base + path, timeout=10)
        ok(f"GET /{path} -> {r.status} ({len(r.read())/1024:.0f} KB)")
    except Exception as e:
        bad(f"GET /{path} failed: {e}")

print("\n" + ("ALL CHECKS PASSED" if not problems else f"{len(problems)} CHECK(S) FAILED"))
if not problems:
    print(f"Opening {base} - look for the green 'Matches the notebook model' badge, then click 'Use the sample data'.")
    webbrowser.open(base)
    try: input("Press Enter here to stop the server... ")
    except EOFError: pass
srv.shutdown()
