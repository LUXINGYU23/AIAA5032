# Source provenance

This standalone course project extracts and adapts the user's existing MIT-licensed implementations. The original MIT copyright notice is retained in LICENSE. Project/API/environment names were normalized to `research_loop` / `RESEARCH`; external benchmark names remain accurate.

| Source | Pinned commit | Material reused |
|---|---|---|
| User's discovery-model repository | `8e9c1fa12b9092cd764481ee88cab8a7c7e864b3` | DNA preparation contracts/catalog, source and artifact verification, start-relative edits and Hamming-posterior design |
| User's research-runtime repository | `847e39a20cda9a3af67d4f974f5bce61327fbcab` | Persistent Pi/Gondolin worker, Python protocol/client/artifact storage, history/tools/receipts/recovery, full CUDA trainer, data preparation and independent checkpoint scorer |

The extraction intentionally keeps one research role with configurable instances. The course orchestration, NumPy GP adapter, structured candidate domains, CPU byte-GPT integration and native macOS isolation were added or simplified for this project. Role-authoring and cross-worker inspection services were removed during the course-scope cleanup. Source hashes and destination mappings for directly migrated files are recorded in `docs/migration-manifest.json`; that manifest describes provenance, while per-run source manifests identify the exact executed checkout.

External scientific resources are pinned at: NucleoBench revision `a6d8b040a4fa80b18266ee5416c904d01f842428`, RSI-Exam public graph revision `66f54935eaa576e27dae446f74c2ce17875c14da`, and the original trainer's pinned flash-attention kernel. Dataset/model licenses and notices remain with their upstream distributions. Neither local holdout splits nor engineering smoke results are represented as official hidden benchmark scores.

The real local text experiment downloads [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), subset `wikitext-103-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Its dataset card identifies Wikipedia as the text source and lists CC BY-SA 3.0 / GFDL. Parquet and extracted text stay in ignored cache/data directories; the source lock, preparation script and run manifest preserve attribution and hashes. The local 8 MiB training subset, byte tokenizer, small CPU model and fixed evaluation prefixes are not the standard full WikiText-103 benchmark protocol.

The 16-candidate batch selector takes the sequential pending-point design from the user's research-runtime selector
(source file SHA-256 `c3d487739213e48e118e162be044a474b10c034ff17e08527aa3f24126e3fbe2`).
Its NumPy fixed-kernel Monte Carlo qNEI implementation is a course adaptation, not a bitwise reproduction of the original
BoTorch qLogNEI implementation. Official DNA baselines execute the pinned NucleoBench optimizer classes in the offline
oracle image; only admission, per-forward budget authorization and receipts are implemented by this project.

## Sequence research and acquisition

The empirical-frequency reservoir, robust-z acquisition tilt/Gumbel selection,
Hamming GP grid likelihood fit and best/recent working set, comprehensive
researcher instructions, sequence-context/compiler tools, and four scientific
skills are adapted from `LUXINGYU23/Large-Discovery-Models` commit
`8e9c1fa12b9092cd764481ee88cab8a7c7e864b3`, specifically
`tasks/nucleobench/core/{selection,hamming_gp}.py` and
`tasks/nucleobench/resources/harness/{profiles/comprehensive_research,tools/sequence_context.mjs,skills}`.
Only the non-policy researcher path is migrated. Original repository license
remains preserved by the existing source notices. Each migrated scientific skill
retains its MIT LICENSE and source commit metadata. Image lock adapted to the
shared Python 3.12 / NumPy 2.2.6 runtime; other package pins retained.

## Native graph coloring

Task resources and method-archive validation are adapted from `LUXINGYU23/BGRSI` commit
`847e39a20cda9a3af67d4f974f5bce61327fbcab`, under
`runtime/src/bgrsi/tasks/rsi_exam/{case_specs/graph_coloring.py,programs.py,resources/cases/johnson1991_leighton_graph_coloring}`.
The task's public solver, `gc_lib.py`, selfcheck, instructions, child entry and normalized
scorer come from [RSI-Exam](https://huggingface.co/datasets/RSI-Exam/RSI-Exam/tree/66f54935eaa576e27dae446f74c2ce17875c14da/johnson1991_leighton_graph_coloring).
The upstream MIT copyright notice is preserved in `tasks/coloring/UPSTREAM_LICENSE`.
Data and anchors are downloaded separately, never committed. Per-file original hashes and
adaptations are recorded in `docs/coloring-migration-manifest.json`. The course adapter retains
its single research role, fixed source feature map and shared GP instead of importing the
original role-control services or model-based representation pipeline.
