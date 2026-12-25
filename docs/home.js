"use strict";

const people = [...document.querySelectorAll("#people li")];
const ranking = document.querySelector("#ranking");
const swap = document.querySelector("#swap");
const decision = document.querySelector("#decision");
const figure = document.querySelector("#framework");
const trace = document.querySelector("#trace");
const traceSwap = document.querySelector("#trace-swap");
const nameOf = person => person.querySelector("strong").textContent;

// Evaluate each rule once for the August request. A prohibition can match too.
const month = document.querySelector("#month").textContent;
const active = people.filter(person => person.dataset.month === month);
for (const person of people) {
  const matches = active.includes(person);
  person.classList.toggle("applies", matches);
  person.querySelector("span").textContent = matches ? "Applies" : "No match";
}

function annotate(node, text) {
  const tag = node.querySelector(".case-value") ?? document.createElement("span");
  tag.className = "case-value";
  tag.textContent = text;
  node.append(tag);
}

// The active set and its local judgments stay fixed when the priority changes.
for (const state of figure.querySelectorAll("[data-local]")) {
  const group = people.filter(person =>
    (active.includes(person) ? person.dataset.decision : "empty") === state.dataset.local
  );
  if (group.length) annotate(state, group.map(nameOf).join(", "));
}
annotate(figure.querySelector(".active-set"), "{" + active.map(nameOf).join(", ") + "}");
const polarities = new Set(active.map(person => person.dataset.decision));
const collective = ["empty", "agree", "disagree"][polarities.size];
figure.querySelector(`[data-group="${collective}"]`).classList.add("observed");

function resolveExample() {
  const order = [...ranking.children];
  const principals = order.map(item => document.getElementById(item.dataset.person));
  const ordered = principals.filter(person => active.includes(person));
  const [governing, other] = ordered;
  order.forEach((item, index) => {
    const person = principals[index];
    const excluded = !active.includes(person);
    item.classList.toggle("excluded", excluded);
    item.classList.toggle("governing", person === governing);
    item.querySelector("small").textContent = excluded ? "Inactive"
      : person === governing ? "Highest active" : "Lower priority";
  });

  const label = governing.dataset.decision;
  const permitted = label === "Permitted";
  decision.dataset.decision = label;
  decision.querySelector("img").src = governing.querySelector("img").src;
  decision.querySelector(".portrait span").textContent = permitted ? "✓" : "×";
  decision.querySelector("strong").textContent = label;
  decision.querySelector("p").textContent =
    `${nameOf(governing)} outranks ${nameOf(other)}.`;
  annotate(figure.querySelector("#selection"), ordered.map(nameOf).join(" ≻ "));
  annotate(figure.querySelector("#resolution"), nameOf(governing) + " → " + (permitted ? "Permit" : "Prohibit"));
}

function swapPriorities() {
  const reversed = swap.getAttribute("aria-pressed") !== "true";
  swap.setAttribute("aria-pressed", String(reversed));
  traceSwap.setAttribute("aria-pressed", String(reversed));
  ranking.append(ranking.children[1]);
  resolveExample();
}
swap.addEventListener("click", swapPriorities);
traceSwap.addEventListener("click", swapPriorities);

function toggleTrace() {
  figure.classList.toggle("tracing", trace.checked);
  traceSwap.disabled = !trace.checked;
}
trace.addEventListener("change", toggleTrace);
figure.querySelector(".trace-bar").hidden = false;
resolveExample();

// Preserve direct links to the detailed theory and individual benchmarks.
function revealSection() {
  const target = document.getElementById(location.hash.slice(1));
  const section = target?.closest("details");
  if (section) {
    section.open = true;
    target.scrollIntoView();
  }
}
document.querySelector('a[href="#results"]').addEventListener("click", () => {
  document.querySelector("#results").open = true;
});
window.addEventListener("hashchange", revealSection);

const { models, mpa, attacks } = studyScores;
const dataset = document.querySelector("#dataset");
const first = document.querySelector("#first");
const second = document.querySelector("#second");
const comparison = document.querySelector("#comparison");

function cell(row, text, header = false) {
  const element = document.createElement(header ? "th" : "td");
  if (header) element.scope = "row";
  element.textContent = text;
  row.append(element);
  return element;
}

function draw() {
  const scores = Object.values(mpa)[dataset.selectedIndex];
  comparison.caption.textContent = `${dataset.value} accuracy for ${first.value} and ${second.value}`;
  const body = comparison.tBodies[0];
  body.replaceChildren();
  models.forEach((model, index) => {
    const row = body.insertRow();
    cell(row, model, true);
    const bars = cell(row, "");
    bars.setAttribute("aria-hidden", "true");
    for (const method of [first, second]) {
      const value = scores[method.value][index];
      const bar = document.createElement("i");
      bar.style.width = value + "%";
      bars.append(bar);
      cell(row, value.toFixed(1) + "%").className = method === first ? "left" : "right";
    }
  });
}

for (const select of [first, second]) {
  Object.keys(Object.values(mpa)[0]).forEach(name => select.add(new Option(name)));
  select.value = select === first ? "PU-One" : "PU-Two";
}
for (const select of [dataset, first, second]) select.addEventListener("change", draw);
draw();

const agentTable = document.querySelector("#attacks");
let currentModel;
for (const [model, attack, before, after] of attacks) {
  if (model !== currentModel) {
    currentModel = model;
    const header = cell(agentTable.tBodies[0].insertRow(), model, true);
    header.colSpan = 3;
    header.className = "group";
    header.scope = "rowgroup";
  }
  const row = agentTable.tBodies[0].insertRow();
  cell(row, attack, true);
  before.forEach((value, index) => {
    const point = cell(row, value + " → ");
    const guarded = document.createElement("b");
    guarded.textContent = after[index];
    point.append(guarded);
  });
}

// Keep the controls inactive until their data and handlers are ready.
for (const control of document.querySelectorAll("#swap, .filters select")) {
  control.disabled = false;
}
toggleTrace();
revealSection();
