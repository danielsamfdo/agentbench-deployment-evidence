#!/usr/bin/env python3
"""Generate paper.pdf from the final manuscript (mirrors main.tex).

No LaTeX toolchain exists on this machine, so this script produces the
publishable reading PDF with fpdf2. main.tex remains the archival source;
every number below is copied from tables.json / the scored traces.
"""
from fpdf import FPDF

OUT = "/Users/tn_family/paper-work/paper.pdf"


def S(t: str) -> str:
    """Sanitize to latin-1 for core fonts."""
    return (
        t.replace("\u03c4", "tau").replace("\u03ba", "kappa")
        .replace("\u2014", "-").replace("\u2013", "-")
        .replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2192", "->").replace("\u00b7", "-")
        .replace("\u00e9", "e").replace("\u2265", ">=")
        .replace("\u00b7", "-")
    )


class Paper(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"page {self.page_no()}/{{nb}}", align="C")

    def h1(self, t):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(0, 0, 0)
        self.ln(4)
        self.multi_cell(0, 7, S(t))
        self.ln(1)

    def h2(self, t):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(0, 0, 0)
        self.ln(2)
        self.multi_cell(0, 6, S(t))
        self.ln(1)

    def para(self, t):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 5.5, S(t))
        self.ln(1.5)

    def bullet(self, t):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        self.cell(6, 5.5, "-")
        self.multi_cell(0, 5.5, S(t))
        self.ln(1)

    def enum(self, n, t):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        self.cell(8, 5.5, f"{n}.")
        self.multi_cell(0, 5.5, S(t))
        self.ln(1)

    def table(self, headers, rows, widths, caption):
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 5, S(caption))
        self.ln(1)
        lh = 5.2
        x0 = (210 - sum(widths)) / 2
        if x0 < 10:
            x0 = 10
        # header
        self.set_x(x0)
        self.set_font("Helvetica", "B", 8.5)
        hlines = [self.multi_cell(w, lh, S(h), dry_run=True, output="LINES")
                  for w, h in zip(widths, headers)]
        hh = max(len(l) for l in hlines) * lh
        if self.get_y() + hh > 275:
            self.add_page()
        self._row(headers, widths, x0, lh, bold=True)
        self.set_font("Helvetica", "", 8.5)
        for r in rows:
            wrapped = [self.multi_cell(w, lh, S(c), dry_run=True, output="LINES")
                       for w, c in zip(widths, r)]
            rh = max(len(l) for l in wrapped) * lh
            if self.get_y() + rh > 275:
                self.add_page()
            self._row(r, widths, x0, lh, bold=False)
        self.ln(3)

    def _row(self, cells, widths, x0, lh, bold):
        wrapped = [self.multi_cell(w, lh, S(c), dry_run=True, output="LINES")
                   for w, c in zip(widths, cells)]
        rh = max(len(l) for l in wrapped) * lh
        y = self.get_y()
        x = x0
        self.set_font("Helvetica", "B" if bold else "", 8.5)
        for w, lines in zip(widths, wrapped):
            self.set_xy(x, y)
            self.rect(x, y, w, rh)
            for i, ln in enumerate(lines):
                self.set_xy(x + 1, y + i * lh)
                self.cell(w - 2, lh, ln)
            x += w
        self.set_xy(x0, y + rh)

    def pipeline(self):
        boxes = ["Log\nstress run", "Extract\nutterances", "Replay in\nsandbox",
                 "Compare\n+ classify"]
        bw, bh, gap = 34, 16, 8
        x0 = (210 - (4 * bw + 3 * gap)) / 2
        y = self.get_y() + 2
        self.set_font("Helvetica", "", 9)
        for i, b in enumerate(boxes):
            x = x0 + i * (bw + gap)
            self.rect(x, y, bw, bh)
            self.set_xy(x, y + 2)
            self.multi_cell(bw, 5, S(b), align="C")
            if i < 3:
                ax = x + bw
                self.line(ax + 1, y + bh / 2, ax + gap - 1, y + bh / 2)
                self.line(ax + gap - 3, y + bh / 2 - 1.5, ax + gap - 1, y + bh / 2)
                self.line(ax + gap - 3, y + bh / 2 + 1.5, ax + gap - 1, y + bh / 2)
        self.set_y(y + bh + 3)
        self.set_font("Helvetica", "I", 9)
        self.multi_cell(0, 5, S("Figure 1: Stress-traffic replay pipeline. "
                                "The same reward and taxonomy score stress and "
                                "replayed outcomes."))
        self.ln(2)

    def ref(self, t):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 5, S(t))
        self.ln(1)


pdf = Paper()
pdf.alias_nb_pages("{nb}")
pdf.set_auto_page_break(True, margin=22)
pdf.add_page()
pdf.set_font("Helvetica", "B", 17)
pdf.multi_cell(0, 8, "From Agent Benchmarks to Deployment Evidence:\n"
                     "A Reproducible Small-Scale Study with an Open Multi-Agent System",
               align="C")
pdf.ln(2)
pdf.set_font("Helvetica", "", 12)
pdf.cell(0, 7, "Daniel Sam Pete Thiyagu", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 10)
pdf.set_text_color(0, 0, 180)
pdf.cell(0, 6, "Code and data: https://github.com/danielsamfdo/agentbench-deployment-evidence",
         align="C", new_x="LMARGIN", new_y="NEXT",
         link="https://github.com/danielsamfdo/agentbench-deployment-evidence")
pdf.set_text_color(0, 0, 0)
pdf.ln(3)

pdf.h1("Abstract")
pdf.para("Benchmark scores for multi-agent LLM systems often do not predict their "
         "behavior under deployment-like conditions. We demonstrate a same-system, "
         "two-regime evaluation protocol on an open three-role multi-agent system "
         "(planner -> executor -> critic) running a local 8B model: N=10 tasks across "
         "tau-bench retail and airline under a benchmark regime (official environments, "
         "clean tools), a stress regime (flaky tools, latency, tighter budgets, explicitly "
         "labeled a production proxy), and a replay regime (logged stress tasks replayed "
         "in a sandbox). Pooled benchmark success is 16.7% (1/6) versus 0% (0/2) under "
         "stress, a gap of 16.7 percentage points on the same system snapshot; within "
         "retail the gap is 25.0 points. All seven benchmark and stress failures share one "
         "primary label, cascading retries, under our documented heuristic taxonomy. Replay "
         "reproduces stress outcomes with 2/2 reward agreement (100%) at a mean 645 tokens "
         "and 334.4 s per task. Every number comes from released JSONL traces; the study is "
         "small by design (N=10) and is presented as a replicable protocol demonstration, "
         "not a population estimate.")
pdf.set_font("Helvetica", "I", 10)
pdf.multi_cell(0, 5.5, S("Keywords: multi-agent systems, LLM evaluation, agent benchmarks, "
                         "deployment, production monitoring, record-and-replay evaluation."))
pdf.ln(1.5)

pdf.h1("1  Introduction")
pdf.para("Multi-agent large language model (LLM) systems are moving from demonstrations "
         "to production in software engineering, customer operations, and decision "
         "support. Yet evaluation remains benchmark-centric: systems are ranked on "
         "curated suites such as SWE-bench [1], AgentBench [2], WebArena [5], tau-bench "
         "[4], and GAIA [3], and those scores are implicitly treated as forecasts of "
         "deployed performance.")
pdf.para("Benchmarks and production differ in ways that matter. Benchmarks use curated "
         "tasks, clean and deterministic tools, generous timeouts, and single-shot "
         "scoring. Production brings real users with shifting intent, noisy and "
         "rate-limited tools, partial failures, strict latency and cost budgets, and "
         "long multi-turn sessions in which early mistakes compound. There is no reason "
         "to expect a score measured under the former to transfer to the latter.")
pdf.para("This paper makes the comparison explicit and replicable without requiring a "
         "live deployment. We build an open multi-agent system, evaluate the same "
         "snapshot under benchmark and deployment-like (stress) conditions, and replay "
         "logged stress tasks in a sandbox. We ask three questions:")
pdf.enum(1, "How large is the benchmark-stress gap for the same system on task success, "
            "latency, tokens, and failure rate?")
pdf.enum(2, "Which failure modes appear under stress, and do benchmarks miss them?")
pdf.enum(3, "Can replaying logged stress traffic in a sandbox reproduce stress outcomes "
            "cheaply enough for routine evaluation?")
pdf.para("Our contributions are: (1) an open three-role multi-agent system with full "
         "JSONL tracing evaluated on public benchmark subsets; (2) a same-system, "
         "two-regime measurement of the benchmark-stress gap with an operational "
         "four-class failure taxonomy and documented detection rules; and (3) a "
         "record-and-replay protocol for agent traffic with a fidelity comparison "
         "against the stressed runs. All code, traces, seeds, and configs are released "
         "at https://github.com/danielsamfdo/agentbench-deployment-evidence "
         "so another team can replicate the study exactly (Section 4).")

pdf.h1("2  Background and Related Work")
pdf.h2("2.1  Agent benchmarks")
pdf.para("Table 1 lists the suites used in this study: the retail and airline domains of "
         "tau-bench, which exercise tool-mediated, multi-turn customer interaction with "
         "an official reward (database-state comparison plus output checks). We use the "
         "official environments, tools, and reward unmodified. Our user side differs from "
         "the default (Section 4.1), so our absolute scores are not comparable to "
         "published tau-bench numbers - only within-study regime gaps are claimed.")
pdf.table(["Suite", "Tasks used", "Scoring", "Version used"],
          [["tau-bench retail [4]", "test ids 0-3 (of 115)", "Official reward",
            "tau_bench 0.1.0 (pip)"],
           ["tau-bench airline [4]", "test ids 0-1 (of 50)", "Official reward",
            "tau_bench 0.1.0 (pip)"]],
          [44, 46, 36, 44],
          "Table 1: Benchmark suites used in this study (official env, tools, and "
          "reward; rule-based user side).")
pdf.h2("2.2  The lab-to-field gap")
pdf.para("It is well established in software engineering and ML operations that offline "
         "metrics degrade on contact with production: data drift, feedback loops, "
         "unseen error paths, and resource contention all contribute. For LLM agents "
         "the gap is wider because benchmark harnesses typically remove exactly the "
         "conditions that dominate deployment failures - flaky tools, ambiguous "
         "user intent, and coordination across long sessions. This study isolates those "
         "conditions in a stress arm rather than requiring live traffic.")
pdf.h2("2.3  Replay and shadow evaluation")
pdf.para("Record-and-replay and shadow-traffic evaluation are standard practice in "
         "backend systems: log real requests, replay them against a new build in a "
         "sandbox, and compare outcomes. Our contribution is the application of this "
         "discipline to multi-agent LLM systems, including a failure taxonomy and a "
         "comparison protocol suited to nondeterministic agents (Section 4.3).")

pdf.h1("3  System Under Evaluation")
pdf.para("Table 2 summarizes the evaluated system (masys). Three roles interact "
         "through strict handoffs with every event traced.")
pdf.table(["Aspect", "Description"],
          [["Agents (count and roles)", "3: planner, executor (ReAct), critic"],
           ["Models", "Qwen3-8B Q4_K_M GGUF for all roles; llama-cpp-python 0.3.38 "
                      "CPU-only, 8 threads, n_ctx 8192, temp 0.2 (agents)"],
           ["Tools", "16 retail / 14 airline env tools + respond (user channel)"],
           ["Orchestration", "Strict planner -> executor -> critic handoffs; at most 12 "
                             "turns (benchmark) / 9 turns (stress, replay); no "
                             "self-termination"],
           ["Task volume", "N=10 study tasks (no live deployment; stress is the proxy)"],
           ["Observation window", "2026-11-30, single-day local runs (UTC)"],
           ["Sampling", "Fixed disclosed ids (Table 1); no filtering"]],
          [52, 118],
          "Table 2: Open multi-agent system under evaluation (shared model for all roles).")
pdf.para("A task flows as follows. The planner makes one LLM call producing a numbered "
         "2-6 step plan from the task brief and tool list. The executor runs a ReAct loop "
         "with a single strict format (Thought: / Action: / Args:); it must ask the user "
         "for identifiers rather than invent them, may not terminate the episode "
         "itself (stray Final: outputs are converted to user messages and logged), and "
         "talks to the user only through respond. The critic makes one advisory call "
         "returning OK/FIX plus a note; the reward always comes from the environment. "
         "Tasks range from single-order modification (retail) to multi-constraint "
         "rebooking (airline). There are no live users: the user side is simulated "
         "(Section 4) and there is no PII.")

pdf.h1("4  Evaluation Method")
pdf.para("We evaluate the same system snapshot under three regimes with identically "
         "defined metrics. All runs are logged as JSONL traces; every number in this "
         "paper is computed from those traces by a released scoring script.")
pdf.h2("4.1  Benchmark protocol")
pdf.para("We run the official tau-bench environments for the suites and task ids in "
         "Table 1 with a budget of 12 executor turns and no other modification, except "
         "the user side: instead of the default GPT-4o user we use a deterministic "
         "rule-based user that quotes the hidden instruction's goal and IDs exactly, "
         "reveals facts only when asked (keyword matching), and ends the episode when "
         "the agent signals completion. Rationale: the local 8B model proved unable to "
         "play the user role faithfully (observed task inversion, e.g. paraphrasing "
         "'return X' as 'place an order'). Absolute scores are therefore not comparable "
         "to published tau-bench numbers; only within-study regime gaps are claimed. An "
         "LLM-user path is kept in the code for ablations.")
pdf.h2("4.2  Stress protocol (production proxy)")
pdf.para("The same suites are rerun on fresh episodes (retail ids 0-1; airline omitted "
         "to hold N=10) with deployment-like faults, explicitly labeled a proxy, not "
         "production traffic: each tool call fails transiently (HTTP 503, no state "
         "change, agent may retry) with p=0.15; each tool call sleeps an extra 800 ms "
         "to simulate downstream latency; and the turn budget tightens to 9. Faults are "
         "seeded per (suite, task) as 20261130 + crc32(suite:task) mod 100000 for "
         "reproducibility. The user channel is never faulted, and grading delegates to "
         "the inner environment so faults never touch the reward path.")
pdf.h2("4.3  Production-traffic replay")
pdf.para("Replay closes the loop between the regimes (Figure 1), adapted to logged "
         "agent traffic:")
pdf.enum(1, "Log. Every stress task is recorded as a JSONL trace: inputs, tool calls "
            "and responses, model version, and outcome.")
pdf.enum(2, "Redact. Nothing to redact: tasks are synthetic benchmark tasks with no PII "
            "or secrets.")
pdf.enum(3, "Sample. Both stress tasks are replayed (retail ids 0-1, N=2, paired with "
            "their stress episodes).")
pdf.enum(4, "Sandbox. Each replay runs against a fresh environment with a scripted user "
            "repeating the stress episode's verbatim utterances and the same fault seed "
            "as its stress pair.")
pdf.enum(5, "Compare. Replay outcomes are scored with the same environment reward; "
            "fidelity is reward agreement plus failure-label agreement.")
pdf.enum(6, "Classify. Replay failures take Table 3 labels and the mix is compared to "
            "the stress pair.")
pdf.para("Replay is nondeterministic (model sampling, timing). At this scale we report a "
         "single replay run per task; the protocol supports majority vote over k runs "
         "for larger replications.")
pdf.pipeline()
pdf.h2("4.4  Failure taxonomy")
pdf.para("Every failed task (reward < 1) receives exactly one primary label from Table 3, "
         "assigned by documented trace heuristics in fixed precedence order (successful "
         "tasks are labeled none). The rules are mechanical and spot-checked by hand; the "
         "paper reports them verbatim so a replication can reuse or challenge them.")
pdf.table(["Mode", "Definition", "Detection rule"],
          [["Cascading retries", "One retry triggers downstream retries, amplifying cost "
                                 "and latency.", "Same tool+args re-issued >= 2 times."],
           ["Tool misuse", "Wrong tool or arguments; ignored tool errors.",
            ">= 2 tool errors (env rejections plus Error: observations in trace)."],
           ["Coordination breakdown", "Agents duplicate, contradict, or block each other.",
            "Critic verdict FIX, or transfer_to_human_agents used."],
           ["Context loss", "Task-critical state dropped across truncation or handoffs.",
            "History truncation fired >= 1 time."],
           ["Other", "None of the above.", "Residual; reported, never silently dropped."]],
          [34, 68, 68],
          "Table 3: Failure taxonomy with detection rules (first match wins; failures only).")
pdf.h2("4.5  Metrics")
pdf.para("Per regime x suite we report N, task success (% of tasks with reward = 1), mean "
         "executor turns, mean agent-side generated tokens (the rule-based user "
         "contributes none), mean wall seconds (CPU-local, disclosed as "
         "non-transferable), and the failure mix. Inference cost is $0 throughout (local "
         "model); tokens per task are reported instead. The benchmark-stress gap "
         "(prediction error) is the absolute difference in task success, in percentage "
         "points: gap = |success_regime - success_stress|.")

pdf.h1("5  Results")
pdf.para("Table 4 reports the headline comparison (N=10: 6 benchmark, 2 stress, "
         "2 replay); per-task outcomes are in Appendix A.")
pdf.table(["Metric", "Benchmark", "Stress (proxy)", "Replay"],
          [["Task success (%)", "16.7 (1/6)", "0.0 (0/2)", "0.0 (0/2)"],
           ["Failure rate (%)", "83.3", "100.0", "100.0"],
           ["Mean turns", "12.0", "9.0", "6.5"],
           ["Mean gen. tokens", "1093", "733", "645"],
           ["Mean latency (s)", "1200.4", "598.5", "334.4"],
           ["Gap (pp vs. stress)", "16.7", "0 (ref)", "0.0"],
           ["N (tasks)", "6", "2", "2"]],
          [50, 40, 40, 40],
          "Table 4: Benchmark vs. stress on the same system snapshot. Gap = absolute "
          "difference in task success (percentage points) versus stress. Latency is "
          "CPU-local wall time; inference cost is $0 (local model).")
pdf.para("Benchmark success overstates stress success by 16.7 percentage points on "
         "pooled tasks (within retail, 25.0 vs. 0%, a 25.0-point gap), while replay "
         "reproduces stress within 0.0 points. Stress shows lower mean latency and "
         "tokens than benchmarks (598.5 s and 733 tokens vs. 1200.4 s and 1093 tokens), "
         "driven by the tighter 9-turn budget rather than by efficiency: every stress "
         "episode still exhausts its budget without succeeding. Retail benchmark latency "
         "is dominated by CPU inference at single-digit tokens/s and should not be "
         "compared to GPU-served deployments.")
pdf.para("Per suite, benchmark retail succeeds 1/4 (25.0%) and benchmark airline 0/2 "
         "(0%). The two paired retail tasks (ids 0-1, run under both regimes) move from "
         "1.0 -> 0.0 (task 0) and 0.0 -> 0.0 (task 1) between benchmark and stress - "
         "suggestive, at N=2, that stress faults turn a marginal success into a failure "
         "rather than merely slowing it down.")
pdf.para("Table 5 breaks failures down by taxonomy class. The dominant failure mode in "
         "every benchmark and stress run is cascading retries: 5/5 benchmark failures "
         "(100%) and 2/2 stress failures (100%) share this primary label, and replay "
         "shows 2/2 coordination breakdown (100%). No benchmark or stress failure is "
         "primarily tool misuse, coordination breakdown, or context loss under the "
         "precedence rules - though airline failures also average 7.5 tool-error "
         "observations per task, folded under cascading retries by precedence, and the "
         "critic returns FIX on all 10 episodes (including the one success), indicating "
         "an uncalibrated reviewer rather than a discriminating one. The replay labels "
         "diverge from their stress pairs: with scripted users the executor repeats less "
         "(0-1 re-issues vs. 4 under stress) and one replay ends early when its 2 logged "
         "utterances run out, so both replays fall through to the FIX-verdict rule.")
pdf.table(["Failure mode", "Benchmark (5)", "Stress (2)", "Replay (2)"],
          [["Cascading retries", "100.0", "100.0", "0.0"],
           ["Context loss", "0.0", "0.0", "0.0"],
           ["Coordination breakdown", "0.0", "0.0", "100.0"],
           ["Tool misuse", "0.0", "0.0", "0.0"],
           ["Other", "0.0", "0.0", "0.0"]],
          [60, 35, 35, 40],
          "Table 5: Failure-mode share (% of failures) by regime.")
pdf.para("Replay fidelity: replayed task success differs from stress by 0.0 pp, with "
         "reward agreement on 2/2 pairs but failure-label agreement on 0/2 pairs. Replay "
         "cost is 645 tokens and 334.4 s per task (mean); inference spend remains $0 "
         "(local model).")

pdf.h1("6  Discussion and Lessons")
pdf.para("Three lessons generalize beyond this replication package.")
pdf.h2("6.1  Report stress metrics alongside benchmark scores.")
pdf.para("Benchmark scores are a starting point, not a forecast. On our snapshot the "
         "benchmark arm reports 16.7% success at 1093 tokens/task while the stress arm "
         "measures 0% at 733 tokens/task. Publishing both pairs - with seeds, N, "
         "budgets, and the user-side disclosure - lets readers judge transfer instead "
         "of assuming it.")
pdf.h2("6.2  Evaluate with logged traffic via replay.")
pdf.para("Replay exercises the same failure dynamics as stress: 2/2 reward agreement "
         "with its stress pairs, though the failure labels diverge (coordination "
         "breakdown under replay vs. cascading retries under stress), showing that "
         "outcome fidelity does not imply mechanism fidelity. Because replay runs in a "
         "sandbox on already-logged traffic with identical seeds, it adds only inference "
         "time rather than live risk, making it practical as a pre-release gate once the "
         "log corpus exists.")
pdf.h2("6.3  Design benchmarks around observed failure modes.")
pdf.para("Our data suggests three concrete benchmark-design proposals: (a) a retry-budget "
         "metric that fails episodes exceeding k identical tool re-issues, since "
         "unbounded retries dominate our failure mass; (b) a flaky-tool split with seeded "
         "transient failures, which flipped a retail success to a failure in our paired "
         "comparison; and (c) a reviewer-calibration check reporting critic "
         "precision/recall against environment rewards, since our critic's 10/10 FIX rate "
         "shows reviewers can be systematically uncalibrated.")

pdf.h1("7  Limitations and Threats to Validity")
pdf.para("Our evidence is N=10 tasks on one open system, one 8B model, and two tau-bench "
         "suites in a single day; the size of the gap will vary elsewhere and no "
         "population claim is made. Success labels come from the official environment "
         "reward, not human review. The user side is rule-based, so absolute scores are "
         "not comparable to LLM-user runs. Failure labels are heuristic (documented, "
         "spot-checked) rather than adjudicated. Latency is CPU-local wall time and does "
         "not transfer to served deployments. Replay fidelity is bounded by "
         "nondeterministic sampling and single-run reporting. We claim correlation "
         "between regime and outcomes, not causation for any single design choice. "
         "Replication at larger N is needed and is directly supported by the released "
         "protocol.")

pdf.h1("8  Conclusion")
pdf.para("Benchmarks remain essential for initial evaluation, but they are insufficient "
         "for predicting deployment-like behavior: on our snapshot they overstate task "
         "success by 16.7 points and every failure collapses into retry loops that "
         "benchmarks neither penalize nor explain. Stress-traffic replay reproduces "
         "stress outcomes within 0.0 points on success (2/2 reward agreement) at "
         "local-inference cost, providing deployment evidence that benchmarks alone "
         "cannot. We urge the community to pair every agent-benchmark claim with stress "
         "metrics and replay-based evaluation, and we release the full apparatus to do so.")
pdf.h2("Reproducibility statement")
pdf.para("Code and data are at https://github.com/danielsamfdo/agentbench-deployment-evidence. "
         "We release the multi-agent system (masys/), benchmark adapters (bench/), stress "
         "and replay harness (stress/), experiment configs and runner (exps/, seeds "
         "fixed), the scoring script (analysis/score.py), and all N=10 JSONL traces "
         "(traces/). Pinned versions: tau_bench 0.1.0, llama-cpp-python 0.3.38, "
         "Qwen3-8B Q4_K_M GGUF. Re-running exps/run_suite.py followed by "
         "analysis/score.py regenerates every number in this paper.")

pdf.h1("Appendix A  Per-task outcomes")
pdf.table(["Regime", "Suite", "Id", "Reward", "Turns", "Tokens", "Sec", "Label"],
          [["benchmark", "retail", "0", "1.0", "12", "1084", "2771.1", "none"],
           ["benchmark", "retail", "1", "0.0", "12", "1060", "918.2", "cascading_retries"],
           ["benchmark", "retail", "2", "0.0", "12", "1024", "427.3", "cascading_retries"],
           ["benchmark", "retail", "3", "0.0", "12", "1050", "2415.4", "cascading_retries"],
           ["benchmark", "airline", "0", "0.0", "12", "1191", "356.9", "cascading_retries"],
           ["benchmark", "airline", "1", "0.0", "12", "1154", "313.7", "cascading_retries"],
           ["stress", "retail", "0", "0.0", "9", "726", "630.3", "cascading_retries"],
           ["stress", "retail", "1", "0.0", "9", "741", "566.6", "cascading_retries"],
           ["replay", "retail", "0", "0.0", "4", "496", "235.8", "coordination_breakdown"],
           ["replay", "retail", "1", "0.0", "9", "794", "432.9", "coordination_breakdown"]],
          [26, 20, 10, 15, 13, 15, 17, 54],
          "Table 6: All N=10 tasks: regime, suite, id, reward, turns, agent gen. tokens, "
          "wall seconds, primary failure label.")

pdf.h1("References")
pdf.ref("[1] Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir "
        "Press, Karthik Narasimhan. SWE-bench: Can Language Models Resolve Real-World "
        "GitHub Issues? ICLR, 2024.")
pdf.ref("[2] Xiao Liu et al. AgentBench: Evaluating LLMs as Agents. arXiv:2308.03688, 2023.")
pdf.ref("[3] Gregoire Mialon, Clementine Fourrier, Craig Swift, Thomas Wolf, Yann LeCun, "
        "Thomas Scialom. GAIA: A Benchmark for General AI Assistants. arXiv:2311.12983, 2023.")
pdf.ref("[4] Shunyu Yao, Howard Chen, Austin Yu, Karthik Narasimhan. tau-bench: A Benchmark "
        "for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045, 2024.")
pdf.ref("[5] Shuyan Zhou et al. WebArena: A Realistic Web Environment for Building "
        "Autonomous Agents. arXiv:2307.13854, 2023.")

pdf.output(OUT)
print("wrote", OUT)
