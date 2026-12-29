"use strict";
// Accuracy: how well the listening does, judged by the barks you have labelled. Thresholds (bark score,
// loudness) and telling dogs apart. The numbers come from /api/accuracy (barktracker/accuracy.py).

const pctText = (v) => v == null ? "–" : `${Math.round(v * 100)}%`;
function accBar(v, cls) { return v == null ? "" : `<span class="accbar ${cls}"><i style="width:${Math.round(v * 100)}%"></i></span>`; }

function accSweep(rows, current, fmt, kind) {
  const near = rows.reduce((best, r) => Math.abs(r.at - current) < Math.abs(best.at - current) ? r : best, rows[0]);
  return `<table class="acc"><thead><tr><th>${kind}</th><th>${t("Real barks kept")}</th><th>${t("False alarms kept")}</th></tr></thead><tbody>
    ${rows.map((r) => `<tr${r === near ? ' class="now"' : ""}><th>${fmt(r.at)}${r === near ? ` <span class="small muted">${t("(about now)")}</span>` : ""}</th>
      <td>${accBar(r.barks, "good")} ${pctText(r.barks)}</td><td>${accBar(r.false_alarms, "bad")} ${pctText(r.false_alarms)}</td></tr>`).join("")}
  </tbody></table>`;
}

function accName(c, names) { return c === 0 ? t("Not a bark") : names[c] || t("Dog {id}", { id: c }); }

async function renderAccuracy() {
  await loadModels(true);
  view.innerHTML = `<section><h1>${t("Accuracy")}</h1><p class="sub">${t("Loading…")}</p></section>`;
  const days = Number(S.accDays || 0);
  let a;
  try { [a] = await Promise.all([api(`/api/accuracy?days=${days}`), loadDogs()]); } catch (e) { view.innerHTML = `<p class="notice err">${esc(e.message)}</p>`; return; }
  if (route.name !== "accuracy") return;
  const names = Object.fromEntries(Object.values(S.dogs).map((d) => [d.id, d.name]));
  const sw = a.sweeps, m = a.matching, x = a.missed;
  const few = sw.barks < 20 || sw.false_alarms < 10;
  view.innerHTML = `
    <section class="dogs-head">
      <div><h1>${t("Accuracy")}</h1>
      <p class="sub" style="max-width:66ch">${t("How well the Pi listens, judged by what you labelled. The more you label, the more reliable these numbers are. Only sounds that were logged can be judged: barks the Pi missed don't show up here.")}</p></div>
      <label>${t("Labels from")} <select id="accDays">${[[0, t("all time")], [7, t("the last 7 days")], [30, t("the last 30 days")]].map(([v, l]) => `<option value="${v}" ${v === days ? "selected" : ""}>${l}</option>`).join("")}</select></label>
    </section>
    <section class="tiles">
      <div class="tile"><span class="small muted">${t("Labelled barks")}</span><strong>${a.labelled}</strong></div>
      <div class="tile"><span class="small muted">${t("Confirmed, unknown dog")}</span><strong>${a.unknown_dog}</strong></div>
      <div class="tile"><span class="small muted">${t("Sound model")}</span><strong>${esc(modelName(a.model))}</strong></div>
      <div class="tile"><span class="small muted">${t("Clips in the log")}</span><strong>${a.clips}</strong></div>
    </section>

    <section class="panel">
      <h2>${t("Bark score")}</h2>
      <p class="small muted">${t("How sure the sound model was that it heard a bark. For each threshold: the share of your {n} confirmed barks and of your {m} “Not a bark” sounds that still count. Good: high on the left, low on the right.", { n: sw.barks, m: sw.false_alarms })} ${t("Now: {pct}%.", { pct: Math.round(a.threshold * 100) })}</p>
      ${few ? `<p class="notice">${t("Few labels so far: read the numbers as a hint.")}</p>` : ""}
      ${sw.barks ? accSweep(sw.score, a.threshold, (v) => `${Math.round(v * 100)}%`, t("Threshold")) : ""}
    </section>

    <section class="panel">
      <h2>${t("Loudness")}</h2>
      <p class="small muted">${t("The loudest point of each sound. Sounds below the level are ignored by the loudness check. Now: {db} dBFS.", { db: a.min_level_dbfs })}</p>
      ${sw.barks ? accSweep(sw.loudness, a.min_level_dbfs, (v) => `${v} dBFS`, t("Level")) : ""}
    </section>

    <section class="panel">
      <h2>${t("Missed barks")}</h2>
      <p class="small muted">${t("Listen to a whole clip. If a bark is missing, add it (Clips → “Add a missed bark”); if nothing is missing, press “Nothing missed”. From the clips checked this way the Pi counts how many barks it found and how many it missed.")}</p>
      <div class="tiles">
        <div class="tile"><span class="small muted">${t("Clips checked")}</span><strong>${x.checked_clips}</strong></div>
        <div class="tile"><span class="small muted">${t("Barks found")}</span><strong>${x.found}</strong></div>
        <div class="tile"><span class="small muted">${t("Barks missed")}</span><strong>${x.missed}</strong></div>
        <div class="tile"><span class="small muted">${t("Share found")}</span><strong>${pctText(x.found_share)}</strong></div>
      </div>
      ${x.checked_clips < 15 ? `<p class="notice">${t("Few clips checked so far: read the share as a hint. Aim for 20 clips or more.")}</p>` : ""}
      ${x.missed ? `<p class="small muted">${t("{pct}% of the missed barks lay outside the clip's logged span (before the first or after the last bark).", { pct: Math.round(x.outside_share * 100) })}</p>` : ""}
      ${x.by_loudness.length ? `<table class="acc"><thead><tr><th>${t("Loudest point")}</th><th>${t("Found")}</th><th>${t("Missed")}</th><th>${t("Share missed")}</th></tr></thead><tbody>
        ${x.by_loudness.map((b) => `<tr><th>${b.from} … ${b.to} dBFS</th><td>${b.found}</td><td>${b.missed}</td><td>${accBar(b.missed_share, "bad")} ${pctText(b.missed_share)}</td></tr>`).join("")}</tbody></table>` : ""}
      <div class="row"><button class="btn primary" id="nextCheck" ${x.to_check ? "" : "disabled"}>${t("Check a random clip")}</button>
        <span class="small muted">${t("{n} clips with audio not checked yet.", { n: x.to_check })}</span></div>
    </section>

    <section class="panel">
      <h2>${t("Telling dogs apart")}</h2>
      ${!m.ready ? `<p class="small muted">${t("Not trained yet: it needs at least {n} labelled barks for a dog (or for “Not a bark”).", { n: m.need || 3 })}</p>` : `
        <p class="small muted">${t("Each of the {n} labelled barks was matched again without itself, as if it were new. Settings now: dogs {a}%, “Not a bark” {b}%.", { n: m.samples, a: Math.round(m.min_conf * 100), b: Math.round(m.min_conf_not_bark * 100) })}</p>
        <div class="tiles">
          <div class="tile"><span class="small muted">${t("Matched at all")}</span><strong>${pctText(m.answered)}</strong></div>
          <div class="tile"><span class="small muted">${t("Right when matched")}</span><strong>${pctText(m.right_when_answered)}</strong></div>
        </div>
        <h3>${t("By dog")}</h3>
        <table class="acc"><thead><tr><th></th><th>${t("Labelled")}</th><th>${t("Found")}</th><th>${t("Right when named")}</th><th>${t("Left unidentified")}</th></tr></thead><tbody>
          ${m.per_class.map((c) => `<tr><th>${esc(accName(c.id, names))}</th><td>${c.samples}</td><td>${pctText(c.found)}</td><td>${pctText(c.right_when_named)}</td><td>${pctText(c.unidentified)}</td></tr>`).join("")}
        </tbody></table>
        <h3>${t("Right at each confidence")}</h3>
        <table class="acc"><thead><tr><th>${t("Confidence")}</th><th>${t("Barks")}</th><th>${t("Right")}</th></tr></thead><tbody>
          ${m.bins.filter((b) => b.n).map((b) => `<tr><th>${Math.round(b.from * 100)}–${Math.round(b.to * 100)}%</th><td>${b.n}</td><td>${accBar(b.right, "good")} ${pctText(b.right)}</td></tr>`).join("")}
        </tbody></table>
        <h3>${t("Who gets mixed up")}</h3>
        <p class="small muted">${t("Rows are what you labelled, columns what the Pi said.")}</p>
        <table class="acc confusion"><thead><tr><th></th>${m.classes.map((c) => `<th>${esc(accName(c, names))}</th>`).join("")}<th>${t("Unidentified")}</th></tr></thead><tbody>
          ${m.classes.map((c, i) => `<tr><th>${esc(accName(c, names))}</th>${m.matrix[i].map((n, j) => `<td class="${j === i ? "diag" : n ? "off" : ""}">${n || ""}</td>`).join("")}</tr>`).join("")}
        </tbody></table>`}
    </section>`;
  $("#nextCheck").onclick = async () => {
    try { const r = await api("/api/accuracy/next-clip"); if (r.id) location.hash = `#/clips/${r.id}`; else toast(t("Every clip with audio is checked")); } catch (e) { toast(e.message); }
  };
  $("#accDays").onchange = (ev) => { S.accDays = Number(ev.target.value); renderAccuracy(); };
}

PAGES.accuracy = renderAccuracy;
