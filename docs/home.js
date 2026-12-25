"use strict";

const people = document.querySelector("#people");
const monthButtons = document.querySelectorAll(".months button");
const swap = document.querySelector("#swap");
const decision = document.querySelector("#decision");

function resolveExample() {
  const month = document.querySelector(".months [aria-pressed=true]").textContent;
  const matches = [...people.children].filter(person => person.dataset.month === month);
  const [winner, other] = matches;
  const label = winner?.dataset.decision ?? "Undecidable";
  for (const person of people.children) {
    person.classList.toggle("winner", person === winner);
    person.querySelector("small").textContent = person === winner ? "Decides"
      : person === other ? "Lower priority" : "Out of scope";
  }
  decision.dataset.decision = label;
  decision.querySelector("span").textContent = label;
  const name = person => person.querySelector("strong").textContent;
  decision.querySelector("p").textContent = !winner ? `No rule covers ${month}.`
    : !other ? `Only ${name(winner)}’s rule applies in ${month}.`
    : `Both rules apply in ${month}. ${name(winner)} outranks ${name(other)}.`;
}

monthButtons.forEach(button => button.addEventListener("click", () => {
  monthButtons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
  resolveExample();
}));

swap.addEventListener("click", () => {
  swap.setAttribute("aria-pressed", String(swap.getAttribute("aria-pressed") !== "true"));
  people.append(people.children[1]);
  resolveExample();
});
resolveExample();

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
for (const control of document.querySelectorAll("button[disabled], select[disabled]")) {
  control.disabled = false;
}
