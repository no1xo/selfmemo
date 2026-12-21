# Independent Review Protocol

The Reviewer did not author the change and evaluates the PR against its task contract.

## Review checklist
- Does the change advance one of the two approved project objectives?
- Is scope limited and consistent with the architecture?
- Are provenance, evidence, confidence, contradiction, abstention, and correction-integrity preserved where relevant?
- Are shared APIs, schemas, persistence, migrations, and compatibility handled safely?
- Are security, privacy, dependency licensing, and local-first boundaries respected?
- Do tests cover positive, negative, boundary, regression, and failure cases appropriate to the change?
- Are test and CI claims supported by actual run IDs and final commit SHA?
- Are unrun benchmarks and limitations disclosed?
- Does the handoff remain accurate and resumable?

## Decision
Return `PASS`, `FAIL`, `BLOCKED`, or `NOT TESTED`, with evidence and file/line references where possible. A review is not approval if it relies only on the implementer's summary. Request changes for missing acceptance evidence. Do not waive required repository checks.

## Factuality review
Do not accept model-generated judgments, synthetic labels, or unreviewed corrections as ground truth. Reject claims of factuality improvement unless the predeclared independent evaluation and quality gates support them.
