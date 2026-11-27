"""Render the same verified audit as interactive HTML, Markdown or JSON."""

from collections import Counter
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from engine import KINDS, PRIORITIES, TYPES

SCOPES = {"set": "Набор требований", "requirement": "Отдельное требование"}


def overview(result):
    issues = result["issues"]
    counts = Counter(issue["priority"] for issue in issues)
    questions = [issue for issue in issues if issue["question"] and issue["owner"]]
    if counts["P0"]:
        verdict = "Сначала устранить блокеры"
        decision = ("По затронутым сценариям нельзя согласовать реализацию и ожидаемые результаты "
                    "тестов. Начните с замечаний P0 и зафиксируйте ответы владельцев требований.")
        status = "blocked"
    elif counts["P1"]:
        verdict = "Нужны уточнения"
        decision = ("По описанным однозначным сценариям можно начать работу. Перед реализацией "
                    "и приёмкой затронутых сценариев уточните замечания P1.")
        status = "review"
    else:
        verdict = "Можно начать работу"
        decision = ("По результатам проверки блокирующих и существенных дефектов не выявлено. "
                    "Используйте реестр для привязки реализации и тестов к исходному ТЗ.")
        status = "ready"
    return {"counts": dict(counts), "questions": questions, "verdict": verdict,
            "decision": decision, "status": status}


def passport(result):
    run = result["run"]
    return {
        "Документ": run["document"], "Входной файл": run["filename"],
        "Запуск (UTC+05:00)": run["started"].replace("T", " "),
        "Модель запроса": run["model"],
        "Ответила модель": ", ".join(run["model_versions"]),
        "Версия агента": run["agent"], "Длительность": f"{run['elapsed_seconds']} с",
        "SHA-256 источника": run["sha256"],
    }


def cite_md(result, ids):
    anchors = result["anchors"]
    return "\n".join(
        "> **" + anchors[ref]["location"] + " · " + ref + "** — "
        + escape(anchors[ref]["text"]).replace("|", "\\|").replace("`", "\\`")
        for ref in ids
    )


def md_cell(text):
    return escape(text).replace("|", "\\|").replace("`", "\\`").replace("\n", " ")


def render_markdown(result):
    stats = overview(result)
    counters = ", ".join(f"{key}: {stats['counts'].get(key, 0)}" for key in PRIORITIES)
    lines = [
        f"# Ревью ТЗ · {md_cell(result['run']['document'])}", "",
        f"## Итог · {stats['verdict']}", "", stats["decision"], "",
        f"Требований: **{len(result['requirements'])}**. "
        f"Замечаний: **{len(result['issues'])}** ({counters}). "
        f"Вопросов: **{len(stats['questions'])}**.", "",
        "## Паспорт прогона", "",
        *(f"- **{name}** — {md_cell(value)}" for name, value in passport(result).items()),
        "",
    ]
    if result["run"]["empty_pages"]:
        lines.extend(["Страницы без извлечённого текста: "
                      + ", ".join(map(str, result["run"]["empty_pages"])) + ".", ""])
    lines.extend(["## Критичные замечания", ""])
    lines.extend(
        (f"- **{issue['id']}** · {md_cell(issue['title'])} "
         f"({', '.join(result['anchors'][ref]['location'] for ref in issue['anchors'])})")
        for issue in result["issues"] if issue["priority"] == "P0"
    )
    if not stats["counts"].get("P0"):
        lines.append("Блокирующих замечаний не выявлено.")
    lines.extend(["", "## Реестр и проверка каждого требования", "",
                  "| ID | ID в ТЗ | Краткая формулировка | Источник | Результат |",
                  "| --- | --- | --- | --- | --- |"])
    for req in result["requirements"]:
        sources = ", ".join(result["anchors"][ref]["location"] for ref in req["anchors"])
        verdict = ", ".join(req["issues"]) or "Замечаний нет"
        lines.append(f"| {req['id']} | {md_cell(req['source_id'] or '—')} | "
                     f"{md_cell(req['summary'])} | {sources} | {verdict} |")
    lines.extend(["", "### Цитаты к выделенным требованиям", ""])
    for req in result["requirements"]:
        lines.extend([f"**{req['id']}** · {TYPES[req['type']]}", "",
                      cite_md(result, req["anchors"]), ""])
    for scope, title in (("set", "Проверка набора требований"),
                         ("requirement", "Замечания к формулировкам")):
        lines.extend([f"## {title}", ""])
        scoped = [issue for issue in result["issues"] if issue["scope"] == scope]
        if not scoped:
            lines.extend(["Замечаний по этому разделу нет.", ""])
        for issue in scoped:
            lines.extend([
                f"### {issue['id']} · {issue['priority']} · {md_cell(issue['title'])}", "",
                f"{KINDS[issue['category']]} · {', '.join(issue['requirements']) or 'весь документ'}",
                "", md_cell(issue["rationale"]), "", cite_md(result, issue["anchors"]), "",
                f"**Правка ТЗ** — {md_cell(issue['change'])}", "",
            ])
            if issue["scenario"]:
                lines.extend([f"**Сценарий приёмки** — {md_cell(issue['scenario'])}", ""])
    lines.extend(["## Вопросы к владельцам требований", ""])
    for issue in stats["questions"]:
        lines.append(f"- **{issue['id']} · {md_cell(issue['owner'])}** — {md_cell(issue['question'])}")
    if not stats["questions"]:
        lines.append("Открытых вопросов по итогам прогона нет.")
    lines.extend(["", "## Методика", "",
                  "Выделение требований → проверка каждого требования → проверка набора → "
                  "сверка замечаний с источником и формирование отчёта. Критерии адаптированы из "
                  "ISO/IEC/IEEE 29148:2018, пп. 5.2.5–5.2.6.", ""])
    return "\n".join(lines)


def evidence_html(result, ids):
    return "".join(
        f'<blockquote><span>{escape(ref)} · {escape(result["anchors"][ref]["location"])}</span>'
        f'<p>{escape(result["anchors"][ref]["text"])}</p></blockquote>'
        for ref in ids
    )


def issue_html(result, issue):
    severity = issue["priority"]
    refs = " ".join(f'<a href="#{req}">{req}</a>' for req in issue["requirements"])
    return f"""
    <article id="{issue['id']}" class="finding" data-priority="{severity}" data-scope="{issue['scope']}">
      <div class="finding-top"><span class="identifier">{issue['id']}</span>
        <span class="badge {severity.lower()}">{severity} · {PRIORITIES[severity]}</span>
        <span class="quiet">{SCOPES[issue['scope']]}</span></div>
      <h3>{escape(issue['title'])}</h3>
      <p>{escape(issue['rationale'])}</p>
      <div class="refs"><span>{KINDS[issue['category']]}</span>{refs}</div>
      <details class="evidence"><summary>Источник и правка</summary>
        <div class="evidence-body">{evidence_html(result, issue['anchors'])}
          <p><strong>Правка ТЗ</strong> {escape(issue['change'])}</p>
          {f'<p><strong>Сценарий приёмки</strong> {escape(issue["scenario"])}</p>' if issue['scenario'] else ''}
        </div>
      </details>
    </article>"""


def row_html(result, req, issue_index):
    ids = req["issues"]
    identifier = escape(req["id"])
    highest = issue_index[ids[0]]["priority"] if ids else "clear"
    issue_links = " ".join(f'<a href="#{issue}">{issue}</a>' for issue in ids)
    indicator = f'{len(ids)} замеч.' if ids else "Замечаний нет"
    return f"""
      <tr id="{identifier}" class="requirement" data-state="{highest}">
        <td><span class="identifier">{identifier}</span></td>
        <td>{escape(req['source_id'] or '—')}</td>
        <td><strong>{escape(req['summary'])}</strong><small>{TYPES[req['type']]}</small>
          <details class="evidence"><summary>Цитата</summary>{evidence_html(result, req['anchors'])}</details>
        </td>
        <td><span class="badge {highest.lower()}">{indicator}</span><div class="refs">{issue_links}</div></td>
      </tr>"""


def render_html(result):
    stats = overview(result)
    run = result["run"]
    issues = result["issues"]
    reqs = result["requirements"]
    counts = stats["counts"]
    index = {issue["id"]: issue for issue in issues}
    metrics = [
        ("Требований", len(reqs), "Записей в реестре", ""),
        ("Замечаний", len(issues), "К пунктам и набору", ""),
        ("Блокеров", counts.get("P0", 0), "Приоритет P0", "metric-danger"),
        ("Вопросов", len(stats["questions"]), "К владельцам ТЗ", "metric-accent"),
    ]
    metric_html = "".join(
        f'<div class="metric {css}"><span>{label}</span><strong>{value:02}</strong><small>{hint}</small></div>'
        for label, value, hint, css in metrics
    )
    breakdown = "".join(
        f'<li><i class="{priority.lower()}"></i><span>{priority} · {label}</span>'
        f'<strong>{counts.get(priority, 0)}</strong></li>' for priority, label in PRIORITIES.items()
    )
    bars = "".join(
        f'<span class="{priority.lower()}" style="flex:{counts.get(priority, 0)}"></span>'
        for priority in PRIORITIES if counts.get(priority, 0)
    )
    scope_counts = Counter(issue["scope"] for issue in issues)
    blockers = [issue for issue in issues if issue["priority"] == "P0"]
    top_links = "".join(
        f'<a href="#{issue["id"]}"><span>{issue["id"]}</span>{escape(issue["title"])}<b aria-hidden="true">↗</b></a>'
        for issue in blockers
    )
    questions = "".join(
        f'<article class="question"><div><span class="badge {issue["priority"].lower()}">{issue["priority"]}</span>'
        f'<span>{escape(issue["owner"])}</span></div><p>{escape(issue["question"])}</p>'
        f'<a href="#{issue["id"]}">К замечанию {issue["id"]} ↗</a></article>'
        for issue in stats["questions"]
    ) or '<p class="quiet">Открытых вопросов по итогам прогона нет.</p>'
    fields = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                     for label, value in passport(result).items())
    warning = ""
    if run["empty_pages"]:
        pages = ", ".join(map(str, run["empty_pages"]))
        warning = f'<p class="warning">Страницы без извлечённого текста: {pages}. Проверьте текстовый слой.</p>'
    findings = "".join(issue_html(result, issue) for issue in issues)
    rows = "".join(row_html(result, req, index) for req in reqs)
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    js = Path(__file__).with_name("report.js").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>SpecReview · {escape(run['document'])}</title>
<style>{css}</style></head><body>
<header class="topbar"><div class="shell top-inner">
  <a class="brand" href="#overview"><span aria-hidden="true" class="brand-mark">✓</span>SpecReview</a>
  <nav aria-label="Разделы отчёта">
    <a href="#overview">Обзор</a><a href="#findings">Замечания</a><a href="#questions">Вопросы</a><a href="#registry">Реестр</a>
  </nav>
  <button class="print" type="button" id="print">Печать / PDF</button>
</div></header>
<main class="shell">
<section id="overview" aria-labelledby="title">
  <div class="hero">
    <div class="hero-content">
      <div class="run-label"><i></i> Статическое ревью требований</div>
      <h1 id="title">{escape(run['document'])}</h1>
      <div class="hero-meta"><span>{escape(run['filename'])}</span><span>{escape(run['started'][:10])}</span>
        <span>{escape(run['model'])}</span></div>
    </div>
    <div class="decision {stats['status']}"><span>ГОТОВНОСТЬ К РАЗРАБОТКЕ</span>
      <strong>{stats['verdict']}</strong><p>{stats['decision']}</p></div>
  </div>
  {warning}
  <div class="metrics">{metric_html}</div>
  <div class="overview-grid">
    <div class="panel"><h2>Что исправить первым</h2>
      <div class="top-links">{top_links or '<p class="quiet">Блокирующих замечаний нет.</p>'}</div>
    </div>
    <div class="panel breakdown"><h2>Приоритеты замечаний</h2>
      <div class="bar" aria-hidden="true">{bars}</div><ul>{breakdown}</ul>
      <p class="quiet">{scope_counts['set']} по набору · {scope_counts['requirement']} по формулировкам</p>
    </div>
  </div>
</section>
<section id="findings" class="section" aria-labelledby="findings-title">
  <div class="section-head"><h2 id="findings-title">Замечания</h2><span>Проверка набора и формулировок</span></div>
  <div class="filters">
    <label>Приоритет<select id="priority"><option value="">Все</option>
      <option>P0</option><option>P1</option><option>P2</option></select></label>
    <label>Область<select id="scope"><option value="">Все</option>
      <option value="set">Набор требований</option><option value="requirement">Отдельные требования</option></select></label>
    <label class="search">Поиск<input id="finding-search" type="search" placeholder="Номер, тема или цитата"></label>
    <output id="finding-count" aria-live="polite">{len(issues)} из {len(issues)}</output>
  </div>
  <p id="no-findings" class="quiet" {'hidden' if issues else ''}>Замечаний по выбранным условиям нет.</p>
  <div class="findings">{findings}</div>
</section>
<section id="questions" class="section" aria-labelledby="questions-title">
  <div class="section-head"><h2 id="questions-title">Вопросы к владельцам ТЗ</h2><span>Открытые решения по приоритету</span></div>
  <div class="questions">{questions}</div>
</section>
<section id="registry" class="section" aria-labelledby="registry-title">
  <div class="section-head"><h2 id="registry-title">Реестр требований</h2><span>Исходные цитаты и результат проверки</span></div>
  <div class="filters">
    <label class="search">Поиск по реестру<input id="registry-search" type="search" placeholder="Номер или формулировка"></label>
    <output id="registry-count" aria-live="polite">{len(reqs)} из {len(reqs)}</output>
  </div>
  <p id="no-requirements" class="quiet" hidden>Требований по выбранным условиям нет.</p>
  <div class="table-wrap"><table><thead><tr>
    <th scope="col">ID</th><th scope="col">ID в ТЗ</th><th scope="col">Требование и источник</th><th scope="col">Результат</th>
  </tr></thead><tbody>{rows}</tbody></table></div>
</section>
<section id="passport" class="section passport" aria-labelledby="passport-title">
  <div class="section-head"><h2 id="passport-title">Паспорт прогона</h2></div>
  <div class="panel"><dl>{fields}</dl></div>
  <p class="method">Выделение требований → проверка формулировок → проверка набора → сверка с источником.
    Критерии адаптированы из <a href="https://www.iso.org/standard/72089.html">ISO/IEC/IEEE 29148:2018</a>, пп. 5.2.5–5.2.6.</p>
</section>
</main><script>{js}</script></body></html>"""


def write_report(result, path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        stats = overview(result)
        output = json.dumps(dict(result, summary={
            key: value for key, value in stats.items() if key != "questions"
        }), indent=2, ensure_ascii=False) + "\n"
    elif suffix == ".md":
        output = render_markdown(result)
    else:
        output = render_html(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(output)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
