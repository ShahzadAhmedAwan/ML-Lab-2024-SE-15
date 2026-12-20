(() => {
  const API = window.API_BASE || "";
  const $ = (id) => document.getElementById(id);
  let opts, ctl, predictionRequest = 0, lastPrice = null, activeModelId = null, modelList = [], saleTypeMap = {};

  /* ---------- formatting (Pakistani style: lakh / crore, 20,01,000) ---------- */
  const fmtLakh = (x) => x >= 100 ? { n: (x / 100).toFixed(2), u: "crore" }
                                  : { n: x.toFixed(x < 10 ? 2 : 1), u: "lakh" };
  const inline = (x) => { const f = fmtLakh(x); return `${f.n} ${f.u}`; };
  const rs = (v) => "Rs " + Number(v).toLocaleString("en-IN");

  /* ---------- build the form from /api/options ---------- */
  const opt = (v, t, sel) => `<option value="${v}"${sel ? " selected" : ""}>${t}</option>`;
  function seg(id, items, current) {
    const available = items.map((it) => typeof it === "string" ? it : it.value);
    const selected = available.includes(current) ? current : available[0];
    $(id).innerHTML = items.map((it, i) => {
      const v = typeof it === "string" ? it : it.value, l = typeof it === "string" ? it : it.label;
      return `<label><input type="radio" name="${id}" value="${v}"${v === selected ? " checked" : ""}><span>${l}</span></label>`;
    }).join("");
  }
  const brandOf = () => opts.brands.find((b) => b.name === $("brand").value);
  const modelOf = () => brandOf().models.find((m) => m.name === $("model").value);
  const label = (m) => m === "Other" ? "Other / not listed" : m;

  function fillModels(keep) {
    const models = brandOf().models;
    $("model").innerHTML = models.map((m) => opt(m.name, label(m.name), m.name === keep)).join("");
    fillYears();
  }
  function fillYears() {
    const m = modelOf(), prev = +$("year").value;
    const years = []; for (let y = m.year_max; y >= m.year_min; y--) years.push(y);
    const pick = years.includes(prev) ? prev : years[Math.min(years.length - 1, Math.floor(years.length * 0.3))];
    $("year").innerHTML = years.map((y) => opt(y, y, y === pick)).join("");
  }
  const radio = (name) => document.querySelector(`input[name=${name}]:checked`)?.value || opts.defaults[name];

  function payload() {
    const raw = $("km").value.replace(/[^\d]/g, "");
    const saleChoice = radio("sale_type");
    return { brand: $("brand").value, model: $("model").value, year: +$("year").value,
             km: raw === "" ? null : Math.min(+raw, opts.km_range[1]), fuel: $("fuel").value,
             condition: radio("condition"), city: $("city").value,
             sale_type: saleTypeMap[saleChoice] || opts.defaults.sale_type };
  }

  /* ---------- rendering ---------- */
  function animateNumber(el, to, unitChanged) {
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || lastPrice === null || unitChanged) { el.textContent = fmtLakh(to).n; lastPrice = to; return; }
    const from = lastPrice, t0 = performance.now(), dur = 350; lastPrice = to;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmtLakh(from + (to - from) * e).n;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function updatePeek() {
    const rect = $("result").getBoundingClientRect();
    const visible = rect.bottom > 0 && rect.top < window.innerHeight;
    $("peek").hidden = visible || !$("priceUnit").textContent;
  }

  function clearEstimate() {
    predictionRequest += 1;
    if (ctl) ctl.abort();
    ctl = null;
    $("resultContent").hidden = true;
    $("resultEmpty").hidden = false;
    $("resultLoading").hidden = true;
    $("error").hidden = true;
    $("resultDetails").open = false;
    $("result").setAttribute("aria-busy", "false");
    $("estimateLabel").textContent = "Get estimate";
    $("estimateButton").disabled = false;
    $("estimateButton").hidden = false;
    $("peek").hidden = true;
    lastPrice = null;
  }

  function render(r, car) {
    $("resultContent").hidden = false;
    $("resultEmpty").hidden = true;
    $("resultLoading").hidden = true;
    const f = fmtLakh(r.price_lakh), prevUnit = $("priceUnit").textContent;
    animateNumber($("priceNum"), r.price_lakh, prevUnit && prevUnit !== f.u);
    $("priceUnit").textContent = f.u;
    $("pkr").textContent = rs(r.price_pkr);
    $("carname").textContent = `${car.year} ${car.brand} ${label(car.model)}`;
    $("peekText").textContent = `${inline(r.price_lakh)}`;

    const w = $("warn"); w.hidden = !r.warning; w.textContent = r.warning || "";

    // range bar: scale to a little beyond the interval
    const lo = r.low_lakh, hi = r.high_lakh, pad = (hi - lo) * 0.35, a = Math.max(0, lo - pad), b = hi + pad;
    const pos = (x) => ((x - a) / (b - a)) * 100;
    $("band").style.left = pos(lo) + "%"; $("band").style.width = (pos(hi) - pos(lo)) + "%";
    $("mark").style.left = pos(r.price_lakh) + "%";
    $("lowL").textContent = inline(lo); $("highL").textContent = inline(hi);
    $("rangeBox").hidden = false;

    const c = r.similar_ads;
    $("comps").hidden = !c;
    if (c) $("comps").innerHTML =
      `<b>${inline(c.median_lakh)}</b> typical asking price<small>${c.n} ${car.brand} ${label(car.model)} ads` +
      `${c.scope === "all years" ? " across all years" : ", model years " + c.scope}. Middle half: ${inline(c.p25_lakh)} to ${inline(c.p75_lakh)}.</small>`;

    drawChart(r.value_by_year, car.year);
    $("resultDetails").hidden = !c && r.value_by_year.length < 3;
    $("error").hidden = true;
    $("result").setAttribute("aria-busy", "false");
    $("estimateLabel").textContent = "Get estimate";
    $("estimateButton").disabled = false;
    $("estimateButton").hidden = true;
    updatePeek();
  }

  function drawChart(pts, year) {
    $("chartBox").hidden = pts.length < 3;
    if (pts.length < 3) return;
    const W = 400, H = 170, L = 34, R = 10, T = 14, B = 26;
    const ys = pts.map((p) => p.year), vs = pts.map((p) => p.price_lakh);
    const x0 = Math.min(...ys), x1 = Math.max(...ys), vmax = Math.max(...vs) * 1.08;
    const X = (y) => L + ((y - x0) / (x1 - x0 || 1)) * (W - L - R);
    const Y = (v) => T + (1 - v / vmax) * (H - T - B);
    const line = pts.map((p, i) => `${i ? "L" : "M"}${X(p.year).toFixed(1)},${Y(p.price_lakh).toFixed(1)}`).join("");
    const area = `${line}L${X(x1)},${H - B}L${X(x0)},${H - B}Z`;
    const step = vmax > 40 ? 20 : vmax > 16 ? 10 : vmax > 8 ? 5 : 2, grid = [];
    for (let v = 0; v <= vmax; v += step) grid.push(v);
    const cur = pts.find((p) => p.year === year), cx = X(year), cy = Y(cur.price_lakh);
    const anchor = cx > W - 70 ? "end" : cx < L + 40 ? "start" : "middle";
    const tick = [x0, Math.round((x0 + x1) / 2), x1];
    $("chart").innerHTML =
      grid.map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("") +
      `<path class="area" d="${area}"/><path class="line" d="${line}"/>` +
      tick.map((y) => `<text class="ax" x="${X(y)}" y="${H - 6}" text-anchor="middle">${y}</text>`).join("") +
      `<circle class="dot" cx="${cx}" cy="${cy}" r="6"/><text class="tag" x="${cx}" y="${cy - 12}" text-anchor="${anchor}">${inline(cur.price_lakh)}</text>`;
    $("chart").setAttribute("aria-label", `Estimated price in lakh by model year, ${x0} to ${x1}`);
  }

  function showError(msg, canRetry = true) {
    $("error").textContent = msg; $("error").hidden = false;
    $("resultContent").hidden = true;
    $("resultEmpty").hidden = false;
    $("resultLoading").hidden = true;
    $("result").setAttribute("aria-busy", "false");
    $("estimateLabel").textContent = canRetry ? "Get estimate" : "Unavailable";
    $("estimateButton").disabled = !canRetry;
    $("estimateButton").hidden = !canRetry;
  }

  /* ---------- talking to the API ---------- */
  async function estimate() {
    if (!opts || !activeModelId) return;
    const car = payload();
    const requestModelId = activeModelId;
    const requestId = ++predictionRequest;
    $("error").hidden = true;
    $("estimateLabel").textContent = "Calculating…";
    $("estimateButton").disabled = true;
    $("estimateButton").hidden = true;
    $("resultEmpty").hidden = true;
    $("resultContent").hidden = true;
    $("resultLoading").hidden = false;
    $("result").setAttribute("aria-busy", "true");
    if (ctl) ctl.abort(); ctl = new AbortController();
    try {
      const query = new URLSearchParams({ model_id: requestModelId });
      const res = await fetch(API + "/api/predict?" + query, { method: "POST", signal: ctl.signal,
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(car) });
      const data = await res.json();
      if (requestId !== predictionRequest || requestModelId !== activeModelId) return;
      if (!res.ok) return showError(typeof data.detail === "string" ? data.detail : "Check the details you entered and try again.");
      render(data, car);
    } catch (e) {
      if (e.name !== "AbortError") showError("Couldn't reach the price service. Check your connection and try again.");
    }
  }

  async function loadOptions(modelId) {
    const query = new URLSearchParams({ model_id: modelId });
    const res = await fetch(API + "/api/options?" + query);
    if (!res.ok) throw new Error("Options request failed");
    opts = await res.json();

    $("brand").innerHTML = opts.brands.map((b, i) => opt(b.name, b.name, i === 0)).join("");
    const first = brandOf().models.find((m) => /Cultus|Civic|Corolla|Alto/.test(m.name)) || brandOf().models[0];
    fillModels(first.name);
    $("fuel").innerHTML = opts.fuels.map((fuel) => opt(fuel, fuel, fuel === opts.defaults.fuel)).join("");
    seg("condition", opts.conditions, opts.defaults.condition);
    saleTypeMap = {};
    const saleChoices = [];
    const addSaleChoice = (label, value) => {
      if (saleChoices.some((choice) => saleTypeMap[choice.value] === value)) return;
      saleChoices.push({ value: label, label });
      saleTypeMap[label] = value;
    };
    opts.sale_types.forEach((item) => {
      const text = `${item.value} ${item.label}`.toLowerCase();
      if (text.includes("cash")) addSaleChoice("Cash", item.value);
      if (text.includes("install")) addSaleChoice("Installment", item.value);
      if (text.includes("leas")) addSaleChoice("Leasing", item.value);
    });
    $("saleField").hidden = saleChoices.length === 0;
    if (saleChoices.length) {
      const selectedSale = saleChoices.find((choice) => saleTypeMap[choice.value] === opts.defaults.sale_type)?.value;
      seg("sale_type", saleChoices, selectedSale || saleChoices[0].value);
    }
    $("city").innerHTML = opts.cities.map((c) => opt(c.value, c.label, c.value === opts.defaults.city)).join("");
    $("km").value = "";

    $("warn").hidden = true;
    $("rangeBox").hidden = true;
    $("comps").hidden = true;
    $("chartBox").hidden = true;
    $("error").hidden = true;
    lastPrice = null;
  }

  async function switchModel() {
    const nextId = $("modelSelector").value;
    if (!nextId || nextId === activeModelId) return;
    const previousId = activeModelId;
    activeModelId = nextId;
    clearEstimate();
    $("modelSelector").disabled = true;
    $("estimateButton").disabled = true;
    $("estimateButton").hidden = false;
    $("estimateLabel").textContent = "Loading model…";
    try {
      await loadOptions(activeModelId);
    } catch (e) {
      activeModelId = previousId;
      $("modelSelector").value = previousId;
      showError("Couldn't load this model's car list. Try selecting it again.");
    } finally {
      $("modelSelector").disabled = false;
      $("estimateLabel").textContent = "Get estimate";
      $("estimateButton").disabled = false;
      $("estimateButton").hidden = false;
    }
  }

  function bindFormEvents() {
    $("brand").addEventListener("change", () => fillModels());
    $("model").addEventListener("change", () => fillYears());
    $("form").addEventListener("change", (event) => {
      if (event.target.id !== "modelSelector") clearEstimate();
    });
    $("km").addEventListener("input", () => {
      const d = $("km").value.replace(/[^\d]/g, "");
      $("km").value = d ? Number(d).toLocaleString("en-IN") : "";
      clearEstimate();
    });
    $("form").addEventListener("submit", (e) => { e.preventDefault(); estimate(); });
    $("peek").addEventListener("click", () => $("result").scrollIntoView({ behavior: "smooth" }));
    // Mobile: show the price bar after an estimate exists and the result is off-screen.
    new IntersectionObserver(updatePeek).observe($("result"));
  }

  async function init() {
    try {
      const res = await fetch(API + "/api/models");
      if (!res.ok) throw new Error("Model list request failed");
      const available = await res.json();
      modelList = available.models;
      if (!modelList.length) throw new Error("No trained models are available");
      $("modelSelector").innerHTML = modelList.map((model) => opt(model.id, model.name)).join("");
      activeModelId = available.default_model_id;
      $("modelSelector").value = activeModelId;
      await loadOptions(activeModelId);
    } catch (e) {
      return showError("Couldn't load the available price models. Check the service and reload the page.", false);
    }
    $("estimateButton").disabled = false;
    $("modelSelector").addEventListener("change", switchModel);
    bindFormEvents();
  }
  init();
})();
