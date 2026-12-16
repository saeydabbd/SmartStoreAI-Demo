import json
import os
from pathlib import Path
from flask import Flask, jsonify, render_template_string, request, send_from_directory
import joblib
import pandas as pd

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

# تحميل نموذج التوصية الهجين (466 KB) وبيانات التنبؤ المحسوبة مسبقاً
recommender = joblib.load(BASE_DIR / "models" / "smartstore_recommender.joblib")
forecast_df = pd.read_csv(BASE_DIR / "results" / "unified_forecast_and_reorder.csv")
forecast_df = forecast_df.fillna({
    "product_name": "Unknown",
    "brand_name": "Unknown",
    "product_segment": "Mid Tier",
    "risk_level": "low",
}).fillna(0)

with open(BASE_DIR / "results" / "unified_summary.json", "r", encoding="utf-8") as f:
    summary_data = json.load(f)

products_rec = recommender["products"]
pid_to_idx = {int(pid): i for i, pid in enumerate(products_rec["product_id"])}
nn_distances, nn_indices = recommender["nn_model"].kneighbors(n_neighbors=6)
copurchase_map = recommender["copurchase_map"]

top_brands_df = (
    forecast_df.groupby("brand_name", as_index=False)
    .agg(
        total_demand=("predicted_next_week_demand", "sum"),
        total_stock=("inv_closing_total", "sum"),
        products_count=("product_id", "count"),
    )
    .sort_values("total_demand", ascending=False)
    .head(10)
)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SmartStoreAI — مختبر اختبار النماذج التفاعلي</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --primary: #3b82f6;
      --success: #10b981; --warning: #f59e0b; --danger: #ef4444;
    }
    * { box-sizing: border-box; font-family: 'Segoe UI', Tahoma, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
    .container { max-width: 1380px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 18px 24px; margin-bottom: 20px; gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.4rem; color: #fff; }
    header p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
    .badge {
      background: rgba(16, 185, 129, 0.15); color: var(--success); border: 1px solid var(--success);
      padding: 6px 14px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;
    }
    .controls {
      display: grid; grid-template-columns: 1fr 1.6fr 1fr; gap: 14px;
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 18px; margin-bottom: 20px;
    }
    @media (max-width: 900px) { .controls { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
    input, select {
      width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: #0f172a; color: #fff; font-size: 0.95rem;
    }
    input:focus, select:focus { outline: none; border-color: var(--primary); }
    .sim-box { display: flex; flex-direction: column; justify-content: center; }
    .sim-row { display: flex; gap: 8px; align-items: center; }
    .btn-reset {
      padding: 10px 12px; background: #334155; color: #fff; border: none; border-radius: 8px;
      cursor: pointer; white-space: nowrap; font-size: 0.85rem;
    }
    .btn-reset:hover { background: #475569; }
    .kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 20px; }
    @media (max-width: 1000px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .kpi .title { color: var(--muted); font-size: 0.82rem; margin-bottom: 6px; }
    .kpi .val { font-size: 1.45rem; font-weight: 700; }
    .kpi .sub { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
    .risk-low { color: var(--success); }
    .risk-high { color: var(--warning); }
    .risk-critical { color: var(--danger); }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 20px; }
    @media (max-width: 950px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    .card h2 { margin: 0 0 14px; font-size: 1.05rem; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
    canvas { width: 100% !important; height: 270px !important; display: block; }
    .rec-item {
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
      padding: 10px 12px; border-radius: 8px; background: #0f172a; margin-bottom: 8px;
      border: 1px solid transparent; cursor: pointer; transition: 0.15s;
    }
    .rec-item:hover { border-color: var(--primary); background: #162238; }
    .rec-name { font-size: 0.9rem; font-weight: 600; }
    .rec-meta { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .pill {
      padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
      background: rgba(59, 130, 246, 0.18); color: #60a5fa; white-space: nowrap;
    }
    .pill-green { background: rgba(16, 185, 129, 0.18); color: #34d399; }
    .static-charts { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 950px) { .static-charts { grid-template-columns: 1fr; } }
    .static-charts img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>SmartStoreAI — لوحة اختبار نماذج الذكاء الاصطناعي</h1>
      <p>نموذج التنبؤ: <strong>{{ winner }}</strong> (دقة {{ accuracy }}%) | الكتالوج: 470 منتجاً و 46 شركة مورّدة</p>
    </div>
    <div class="badge">● نسخة سحابية تفاعلية للفريق</div>
  </header>

  <div class="controls">
    <div>
      <label>1. فلترة حسب الشركة المورّدة أو البحث بالاسم/الرقم:</label>
      <div style="display:flex; gap:8px;">
        <select id="brandFilter" style="width:45%;">
          <option value="">كل الشركات (46)</option>
        </select>
        <input type="text" id="searchInput" placeholder="ابحث باسم المنتج أو رقمه (1-470)..." />
      </div>
    </div>
    <div>
      <label>2. اختر المنتج المراد اختباره (انقر على أي توصية بالأسفل للانتقال إليها فوراً):</label>
      <select id="productSelect"></select>
    </div>
    <div class="sim-box">
      <label>3. محاكاة المخزون الحالي (What-If Simulator): <strong id="simLabel" style="color:#60a5fa;">فعلي</strong></label>
      <div class="sim-row">
        <input type="range" id="stockSlider" min="0" max="3200" step="10" value="1911" />
        <input type="number" id="stockNumber" min="0" max="10000" style="width:95px;" />
        <button class="btn-reset" id="resetStockBtn">فعلي</button>
      </div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="title">الطلب المتوقع (الأسبوع القادم)</div>
      <div class="val" id="kpiDemand" style="color:#60a5fa;">—</div>
      <div class="sub" id="kpiPrevSales">مبيعات آخر أسبوع: —</div>
    </div>
    <div class="kpi">
      <div class="title">المخزون المعروض (50 فرع)</div>
      <div class="val" id="kpiStock">—</div>
      <div class="sub" id="kpiActualStock">المخزون الفعلي: —</div>
    </div>
    <div class="kpi">
      <div class="title">المطلوب لتغطية شهر + أمان</div>
      <div class="val" id="kpiRequired">—</div>
      <div class="sub" id="kpiSafety">مخزون الأمان: —</div>
    </div>
    <div class="kpi">
      <div class="title">كمية الشراء المقترحة من المورد</div>
      <div class="val" id="kpiOrder">—</div>
      <div class="sub" id="kpiCost">التكلفة التقديرية: —</div>
    </div>
    <div class="kpi">
      <div class="title">تقييم خطورة المخزون</div>
      <div class="val" id="kpiRisk">—</div>
      <div class="sub" id="kpiBrand">الشركة المورّدة: —</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>📊 مخطط تحليل الطلب والمخزون للمنتج المختار</h2>
      <canvas id="productChart"></canvas>
    </div>
    <div class="card">
      <h2>🏆 مقارنة دقة نماذج التنبؤ (Accuracy % — أعلى أفضل)</h2>
      <canvas id="benchmarkChart"></canvas>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>🔁 بدائل مشابهة بالمواصفات والسعر (Content-Based)</h2>
      <div id="similarList"></div>
    </div>
    <div class="card">
      <h2>🛒 منتجات تُشترى معه في نفس الفاتورة (Market Basket)</h2>
      <div id="basketList"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>🏭 أعلى 10 شركات مورّدة حسب الطلب الأسبوعي المتوقع</h2>
      <canvas id="brandsChart"></canvas>
    </div>
    <div class="card">
      <h2>🧠 أهم العوامل التي اعتمد عليها الذكاء الاصطناعي</h2>
      <canvas id="featuresChart"></canvas>
    </div>
  </div>

  <div class="card">
    <h2>🖼️ المخططات الأصلية عالية الدقة المُخرجة من التدريب</h2>
    <div class="static-charts">
      <img src="/charts/01_forecast_benchmark.png" alt="Benchmark" />
      <img src="/charts/02_actual_vs_predicted.png" alt="Actual vs Predicted" />
      <img src="/charts/03_feature_importance.png" alt="Feature Importance" />
      <img src="/charts/04_top_copurchase_pairs.png" alt="Co-Purchase Pairs" />
    </div>
  </div>
</div>

<script>
const ALL_PRODUCTS = {{ products_json | safe }};
const BENCHMARK_DATA = {{ benchmark_json | safe }};
const TOP_BRANDS = {{ brands_json | safe }};
const TOP_FEATURES = {{ features_json | safe }};

function drawBarChart(canvasId, labels, values, colors, horizontal = false, suffix = "") {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  const maxVal = Math.max(...values, 1) * 1.15;

  if (!horizontal) {
    const padL = 46, padR = 16, padT = 24, padB = 54;
    const chartW = W - padL - padR, chartH = H - padT - padB;
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = padT + (chartH * g) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillStyle = "#94a3b8"; ctx.font = "11px Segoe UI"; ctx.textAlign = "right";
      ctx.fillText(Math.round(maxVal * (1 - g / 4)), padL - 6, y + 4);
    }
    const barW = Math.min(48, (chartW / labels.length) * 0.58);
    labels.forEach((lbl, i) => {
      const x = padL + (chartW / labels.length) * (i + 0.5) - barW / 2;
      const h = (values[i] / maxVal) * chartH;
      const y = padT + chartH - h;
      ctx.fillStyle = colors[i % colors.length];
      ctx.beginPath(); ctx.roundRect(x, y, barW, h, [6, 6, 0, 0]); ctx.fill();

      ctx.fillStyle = "#f8fafc"; ctx.font = "bold 11px Segoe UI"; ctx.textAlign = "center";
      ctx.fillText(values[i] + suffix, x + barW / 2, y - 6);

      ctx.fillStyle = "#cbd5e1"; ctx.font = "11px Segoe UI";
      lbl.split(" ").forEach((w, wi) => ctx.fillText(w, x + barW / 2, padT + chartH + 16 + wi * 13));
    });
  } else {
    const padL = 165, padR = 45, padT = 10, padB = 20;
    const chartW = W - padL - padR, chartH = H - padT - padB;
    const rowH = chartH / labels.length;
    const barH = Math.min(20, rowH * 0.62);
    labels.forEach((lbl, i) => {
      const y = padT + rowH * i + (rowH - barH) / 2;
      const w = (values[i] / maxVal) * chartW;
      ctx.fillStyle = colors[i % colors.length];
      ctx.beginPath(); ctx.roundRect(padL, y, Math.max(4, w), barH, [0, 5, 5, 0]); ctx.fill();

      ctx.fillStyle = "#cbd5e1"; ctx.font = "11px Segoe UI"; ctx.textAlign = "right";
      ctx.fillText(lbl.slice(0, 24), padL - 8, y + barH / 2 + 4);

      ctx.fillStyle = "#f8fafc"; ctx.font = "bold 11px Segoe UI"; ctx.textAlign = "left";
      ctx.fillText(values[i] + suffix, padL + w + 6, y + barH / 2 + 4);
    });
  }
}

function populateFilters() {
  const brands = [...new Set(ALL_PRODUCTS.map(p => p.brand_name))].sort();
  const brandSel = document.getElementById("brandFilter");
  brands.forEach(b => {
    const opt = document.createElement("option");
    opt.value = b; opt.textContent = b;
    brandSel.appendChild(opt);
  });
  renderProductOptions();
}

function renderProductOptions(selectPid = null) {
  const brand = document.getElementById("brandFilter").value;
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const sel = document.getElementById("productSelect");
  const prevVal = selectPid || Number(sel.value) || 5;

  const filtered = ALL_PRODUCTS.filter(p => {
    if (brand && p.brand_name !== brand) return false;
    if (q && !String(p.product_id).includes(q) && !p.product_name.toLowerCase().includes(q) && !p.brand_name.toLowerCase().includes(q)) return false;
    return true;
  });

  sel.innerHTML = "";
  if (filtered.length === 0) {
    const opt = document.createElement("option");
    opt.textContent = "لا يوجد منتج مطابق (الأرقام المتاحة 1 إلى 470)";
    sel.appendChild(opt);
    return;
  }
  filtered.forEach(p => {
    const opt = document.createElement("option");
    opt.value = p.product_id;
    opt.textContent = `#${p.product_id} | ${p.brand_name} — ${p.product_name} ($${p.unit_price})`;
    sel.appendChild(opt);
  });
  if (filtered.some(p => p.product_id === prevVal)) sel.value = prevVal;
  loadProduct(Number(sel.value), true);
}

async function loadProduct(pid, resetStock = false) {
  if (!pid) return;
  const simVal = resetStock ? "" : document.getElementById("stockNumber").value;
  const url = resetStock ? `/api/analyze/${pid}` : `/api/analyze/${pid}?sim_stock=${simVal}`;
  const res = await fetch(url);
  const data = await res.json();
  if (data.error) return;

  const f = data.forecast;
  if (resetStock) {
    document.getElementById("stockSlider").value = Math.min(3200, f.inv_closing_total);
    document.getElementById("stockNumber").value = f.inv_closing_total;
  }
  const isSim = f.displayed_stock !== f.inv_closing_total;
  document.getElementById("simLabel").textContent = isSim ? `محاكاة (${f.displayed_stock} قطعة)` : "فعلي";

  document.getElementById("kpiDemand").textContent = f.predicted_next_week_demand + " قطعة";
  document.getElementById("kpiPrevSales").textContent = `آخر أسبوع: ${f.units_sold} | متوسط 4 أسابيع: ${f.roll_4w_mean}`;
  document.getElementById("kpiStock").textContent = f.displayed_stock + " قطعة";
  document.getElementById("kpiActualStock").textContent = `الفعلي في المستودعات: ${f.inv_closing_total}`;
  document.getElementById("kpiRequired").textContent = f.required_4w_stock + " قطعة";
  document.getElementById("kpiSafety").textContent = `مخزون الأمان: ${f.safety_stock} قطعة`;
  document.getElementById("kpiOrder").textContent = f.recommended_order_qty + " قطعة";
  document.getElementById("kpiCost").textContent = `التكلفة: $${f.estimated_order_cost.toLocaleString()}`;

  const riskEl = document.getElementById("kpiRisk");
  riskEl.textContent = f.risk_level.toUpperCase();
  riskEl.className = "val risk-" + f.risk_level;
  document.getElementById("kpiBrand").textContent = `المورّد: ${f.brand_name} (${f.product_segment})`;

  drawBarChart(
    "productChart",
    ["آخر أسبوع", "متوسط 4 أسابيع", "توقع القادم", "مخزون الأمان", "مطلوب لشهر", "المخزون الحالي", "الطلب المقترح"],
    [f.units_sold, f.roll_4w_mean, f.predicted_next_week_demand, f.safety_stock, f.required_4w_stock, f.displayed_stock, f.recommended_order_qty],
    ["#64748b", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ef4444"]
  );

  document.getElementById("similarList").innerHTML = data.similar.map(s => `
    <div class="rec-item" onclick="jumpToProduct(${s.product_id})">
      <div>
        <div class="rec-name">#${s.product_id} — ${s.name}</div>
        <div class="rec-meta">${s.brand} | السعر: $${s.price}</div>
      </div>
      <span class="pill">تشابه ${(s.similarity * 100).toFixed(1)}%</span>
    </div>
  `).join("");

  const basBox = document.getElementById("basketList");
  if (data.bought_together.length === 0) {
    basBox.innerHTML = `<p style="color:var(--muted);">لا توجد قواعد ارتباط فوق حد الثقة (Lift > 1.05) لهذا المنتج.</p>`;
  } else {
    basBox.innerHTML = data.bought_together.map(b => `
      <div class="rec-item" onclick="jumpToProduct(${b.consequent_id})">
        <div>
          <div class="rec-name">#${b.consequent_id} — ${b.consequent_name}</div>
          <div class="rec-meta">تكرر معاً في ${b.co_occurrence} فاتورة | ثقة ${b.confidence_pct}%</div>
        </div>
        <span class="pill pill-green">Lift ${b.lift}</span>
      </div>
    `).join("");
  }
}

function jumpToProduct(pid) {
  document.getElementById("brandFilter").value = "";
  document.getElementById("searchInput").value = "";
  renderProductOptions(pid);
}

function renderStaticCharts() {
  drawBarChart(
    "benchmarkChart",
    BENCHMARK_DATA.map(d => d.Model.replace(" (Log-Ratio)", "")),
    BENCHMARK_DATA.map(d => d.Accuracy_pct),
    BENCHMARK_DATA.map((d, i) => i === 0 ? "#10b981" : (d.Model.includes("Raw") ? "#ef4444" : "#3b82f6")),
    true, "%"
  );
  drawBarChart(
    "brandsChart",
    TOP_BRANDS.map(b => b.brand_name),
    TOP_BRANDS.map(b => Math.round(b.total_demand)),
    ["#0ea5e9", "#3b82f6", "#6366f1", "#8b5cf6", "#10b981"],
    true, ""
  );
  const topF = TOP_FEATURES.slice(0, 8);
  drawBarChart(
    "featuresChart",
    topF.map(f => f.feature),
    topF.map(f => Number((f.importance * 1000).toFixed(2))),
    ["#f59e0b", "#3b82f6", "#10b981"],
    true, ""
  );
}

document.getElementById("brandFilter").addEventListener("change", () => renderProductOptions());
document.getElementById("searchInput").addEventListener("input", () => renderProductOptions());
document.getElementById("productSelect").addEventListener("change", e => loadProduct(Number(e.target.value), true));
document.getElementById("stockSlider").addEventListener("input", e => {
  document.getElementById("stockNumber").value = e.target.value;
  loadProduct(Number(document.getElementById("productSelect").value), false);
});
document.getElementById("stockNumber").addEventListener("input", e => {
  document.getElementById("stockSlider").value = Math.min(3200, Number(e.target.value));
  loadProduct(Number(document.getElementById("productSelect").value), false);
});
document.getElementById("resetStockBtn").addEventListener("click", () => {
  loadProduct(Number(document.getElementById("productSelect").value), true);
});
window.addEventListener("resize", () => {
  renderStaticCharts();
  loadProduct(Number(document.getElementById("productSelect").value), false);
});

populateFilters();
renderStaticCharts();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    m1 = summary_data["model_1_forecaster"]
    best_acc = m1["comparison_table"][0]["Accuracy_pct"]
    products_list = forecast_df[["product_id", "product_name", "brand_name", "unit_price"]].sort_values("product_id").to_dict(orient="records")
    return render_template_string(
        HTML_TEMPLATE,
        winner=m1["winner"],
        accuracy=best_acc,
        products_json=json.dumps(products_list, ensure_ascii=False),
        benchmark_json=json.dumps(m1["comparison_table"], ensure_ascii=False),
        brands_json=json.dumps(top_brands_df.to_dict(orient="records"), ensure_ascii=False),
        features_json=json.dumps(m1["top_features"], ensure_ascii=False),
    )

@app.route("/api/analyze/<int:pid>")
def analyze_product(pid: int):
    sub = forecast_df[forecast_df["product_id"] == pid]
    if sub.empty:
        return jsonify({"error": f"المنتج رقم {pid} غير موجود"}), 404

    row = sub.iloc[0].to_dict()
    sim_stock_param = request.args.get("sim_stock", default=None, type=int)
    displayed_stock = max(0, sim_stock_param) if sim_stock_param is not None else int(row["inv_closing_total"])

    pred_demand = float(row["predicted_next_week_demand"])
    required_4w = int(row["required_4w_stock"])
    rec_order = max(0, required_4w - displayed_stock)

    if displayed_stock < pred_demand * 1.5:
        risk = "critical"
    elif rec_order > 0:
        risk = "high"
    else:
        risk = "low"

    row["displayed_stock"] = displayed_stock
    row["recommended_order_qty"] = rec_order
    row["estimated_order_cost"] = round(rec_order * float(row["unit_cost"]), 2)
    row["risk_level"] = risk

    similar = []
    idx = pid_to_idx.get(pid)
    if idx is not None:
        for rank, j in enumerate(nn_indices[idx][:5]):
            p_row = products_rec.iloc[j]
            similar.append({
                "product_id": int(p_row["product_id"]),
                "name": str(p_row["product_name"]),
                "brand": str(p_row["brand_name"]),
                "price": float(p_row["unit_price"]),
                "similarity": round(float(1 - nn_distances[idx][rank]), 3),
            })

    bought_together = copurchase_map.get(pid, [])[:5]
    return jsonify({"forecast": row, "similar": similar, "bought_together": bought_together})

@app.route("/charts/<path:filename>")
def serve_charts(filename: str):
    return send_from_directory(BASE_DIR / "charts", filename)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)