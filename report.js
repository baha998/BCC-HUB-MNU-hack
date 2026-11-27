"use strict";

const byId = (id) => document.getElementById(id);
const findings = [...document.querySelectorAll(".finding")];
const requirements = [...document.querySelectorAll(".requirement")];
const normalize = (text) => text.toLocaleLowerCase("ru").replaceAll("ё", "е").trim();
const indexedText = new Map(
  [...findings, ...requirements].map((item) => [item, normalize(item.textContent)])
);

function filterRows(rows, predicate, counter, empty) {
  let visible = 0;
  for (const row of rows) {
    row.hidden = !predicate(row);
    if (!row.hidden) visible += 1;
  }
  byId(counter).value = `${visible} из ${rows.length}`;
  byId(empty).hidden = visible > 0;
}

function filterFindings() {
  const priority = byId("priority").value;
  const scope = byId("scope").value;
  const query = normalize(byId("finding-search").value);
  filterRows(findings, (item) => (
    (!priority || item.dataset.priority === priority) &&
    (!scope || item.dataset.scope === scope) &&
    indexedText.get(item).includes(query)
  ), "finding-count", "no-findings");
}

function filterRegistry() {
  const query = normalize(byId("registry-search").value);
  filterRows(requirements, (item) => indexedText.get(item).includes(query),
    "registry-count", "no-requirements");
}

function revealTarget() {
  const target = byId(location.hash.slice(1));
  if (!target) return;
  if (target.classList.contains("finding")) {
    if (target.hidden) {
      for (const id of ["priority", "scope", "finding-search"]) byId(id).value = "";
      filterFindings();
    }
    target.querySelector("details").open = true;
  }
  if (target.classList.contains("requirement")) {
    if (target.hidden) {
      byId("registry-search").value = "";
      filterRegistry();
    }
    target.querySelector("details").open = true;
  }
  if (target.matches(".finding, .requirement")) {
    requestAnimationFrame(() => target.scrollIntoView({ block: "start" }));
  }
}

byId("priority").addEventListener("change", filterFindings);
byId("scope").addEventListener("change", filterFindings);
byId("finding-search").addEventListener("input", filterFindings);
byId("registry-search").addEventListener("input", filterRegistry);
byId("print").addEventListener("click", () => window.print());
window.addEventListener("hashchange", revealTarget);
revealTarget();

const closedForPrint = new Set();
window.addEventListener("beforeprint", () => {
  for (const details of document.querySelectorAll("details:not([open])")) {
    closedForPrint.add(details);
    details.open = true;
  }
});
window.addEventListener("afterprint", () => {
  for (const details of closedForPrint) details.open = false;
  closedForPrint.clear();
});
