"use strict";
// Settings → Microphone and detection → "Learn from my labels": the small stage learned from what you
// labelled, behind the fmn model (learn.py). Learn, apply (by hand or once a day), download, upload.

let learnTimer = null;

async function drawLearn() {
  const el = $("#sec-learn"); if (!el) return;
  let s;
  try { s = await api("/api/learn"); } catch (e) { el.innerHTML = `<div class="notice err">${esc(e.message)}</div>`; return; }
  if (!el.isConnected) return;
  const st = s.stage, n = s.labels, r = st?.results?.[String(s.max_lost)];
  const busy = s.busy ? (s.busy === "apply" ? t("Applying…") : t("Learning… the first time this can take a few minutes.")) : "";
  const tested = r
    ? t("In the test on days it hadn't seen, it set aside {removed} of 100 false alarms and lost {lost} of 100 real barks.", { removed: Math.round(r.removed * 100), lost: Math.round(r.lost * 100) })
    : "";
  el.innerHTML = `<div class="panel form">
    <h2>${t("Learn from my labels")}</h2>
    <p class="small muted intro">${t("A small extra step behind the sound model learns from the clips you labelled which barks were false alarms. It can only mark a logged sound “Not a bark”, never add one, and only in clips you haven't checked. Your labels always win.")}</p>
    ${s.usable ? `<p class="small">${t("Labelled so far ({model}): {barks} barks, {non} “Not a bark”, from {days} days.", { model: esc(modelName(s.model)), barks: n.barks, non: n.non_barks, days: n.days })}</p>`
      : `<div class="notice">${t("Learning needs one of the fmn models (Settings → Sound model)")}</div>`}
    ${st ? `<p class="small">${st.source === "upload" ? t("Uploaded on {date}, for {model}. Judged on your labels.", { date: fmtDay(st.created), model: esc(modelName(st.base)) })
      : t("Learned on {date} with {model}.", { date: fmtDay(st.created), model: esc(modelName(st.base)) })} ${tested}</p>` : ""}
    ${st && s.problem ? `<div class="notice">${t("Can't be applied yet:")} ${esc(s.problem)}</div>` : ""}
    ${busy ? `<p class="small muted" aria-live="polite">${busy}</p>` : ""}
    ${s.error ? `<div class="notice err">${esc(s.error)}</div>` : ""}
    ${s.last ? `<p class="small muted">${t("Last applied {when}: {aside} of {judged} new sounds set aside.", { when: `${fmtDay(s.last.at)}, ${fmtTime(s.last.at)}`, aside: s.last.set_aside, judged: s.last.judged })}</p>` : ""}
    <div class="grid3">
      <label>${t("Apply")}<select id="learnApply">
        <option value="manual" ${s.apply === "manual" ? "selected" : ""}>${t("Only when I press the button")}</option>
        <option value="daily" ${s.apply === "daily" ? "selected" : ""}>${t("Automatically, at most once a day")}</option></select></label>
      <label>${t("Strictness")}<select id="learnStrict">${[2, 5, 10].map((k) => `<option value="${k}" ${s.max_lost === k ? "selected" : ""}>${t("Lose at most {n} of 100 real barks", { n: k })}</option>`).join("")}</select></label>
    </div>
    <div class="row">
      <button type="button" class="btn primary" id="learnGo" ${!s.usable || s.busy ? "disabled" : ""}>${t("Learn now")}</button>
      <button type="button" class="btn" id="learnRun" ${s.problem || s.busy ? "disabled" : ""}>${t("Apply now")}</button>
      ${s.set_aside ? `<button type="button" class="btn" id="learnUndo">${t("Take back all {n}", { n: s.set_aside })}</button>` : ""}
    </div>
    <div class="row">
      ${st ? `<a class="btn" href="/api/learn/file" download>${t("Download")}</a>` : ""}
      <button type="button" class="btn" id="learnUp">${t("Upload")}</button><input type="file" id="learnFile" accept=".json,application/json" hidden>
      ${st ? `<button type="button" class="btn danger" id="learnDel">${t("Delete")}</button>` : ""}
    </div>
  </div>`;
  const act = async (fn) => { try { await fn(); } catch (e) { toast(e.message); } drawLearn(); };
  const save = (key, value) => act(() => saveApp({ [key]: value }, t("Saved")));
  $("#learnApply").onchange = (e) => save("learn.apply", e.target.value);
  $("#learnStrict").onchange = (e) => save("learn.max_lost", Number(e.target.value));
  $("#learnGo").onclick = () => act(() => api("/api/learn", { method: "POST" }));
  $("#learnRun").onclick = () => act(() => api("/api/learn/apply", { method: "POST" }));
  const undo = $("#learnUndo");
  if (undo) undo.onclick = () => act(async () => {
    if (!confirm(t("Count the sounds that were set aside as barks again? Applying is then set to “by hand”."))) return;
    const res = await api("/api/learn/undo", { method: "POST" });
    toast(t("{n} sounds restored", { n: res.restored }));
  });
  $("#learnUp").onclick = () => $("#learnFile").click();
  $("#learnFile").onchange = (e) => act(async () => {
    const file = e.target.files[0]; if (!file) return;
    if (st && !confirm(t("Replace what is stored now with the file?"))) return;
    await api("/api/learn/file", { method: "PUT", body: await file.text() });
    toast(t("Uploaded"));
  });
  const del = $("#learnDel");
  if (del) del.onclick = () => act(async () => {
    if (confirm(t("Delete what was learned? Sounds already set aside stay that way."))) await api("/api/learn/file", { method: "DELETE" });
  });
  clearTimeout(learnTimer);
  if (s.busy) learnTimer = setTimeout(drawLearn, 2000);
}
