# Public Documentation Cleanup Design

## Goal

Present KVCalc solely as an offline engineering calculator for KV-cache capacity, distributed communication volume, topology mapping, and analytic transfer-time estimation. Public documentation must be concrete enough for a new user to install the package, choose valid inputs, run representative scenarios, verify the arithmetic, and understand modeling limits without reading source code.

## Scope

The change is documentation- and terminology-only. It does not alter formulas, presets, validation rules, result classes, or report values.

1. Replace `README.md` with a detailed Chinese operating guide.
2. Rename the existing specialist handbook to `docs/engineering-guide.md` and retain its technical derivations while rewriting its framing as engineering validation material.
3. Replace legacy purpose-specific terminology in CLI help, Web UI labels, source comments, tests, and retained design records with neutral engineering language.
4. Update documentation tests for the new filenames, headings, commands, and concrete examples.
5. Preserve Git history; do not delete useful derivations merely to remove old framing.

## README Structure

The README will explain the following in operational order:

1. What the program calculates and what it does not measure.
2. Requirements, clone, installation, and offline-runtime behavior.
3. A two-minute first run with expected numeric output.
4. Model presets and how to inspect their exact parameters.
5. `kv`, `comm`, and `analyze` command purposes with copyable examples.
6. Manual MHA/GQA/MQA/MLA model input.
7. Workload, paging, parallelism, topology, bandwidth, and output-format parameters.
8. Formula derivations with substituted values and units.
9. A required scenario matrix: preset inspection; standard MHA, GQA, and MQA KV; absorbed and naive MLA KV; paging and capacity budget; TP communication; multi-node topology and time; combined analysis; JSON automation; and Web UI.
10. How to interpret `EXACT`, `LOWER_BOUND`, and `ESTIMATE`.
11. Web UI operation, JSON automation, common errors, limitations, and test commands.

Every example will state the question being answered, the command to run, the important output, and what that output means. Every documented shell command must be executable as written after following the installation section.

## Terminology Migration

- The handbook becomes an engineering guide.
- Web UI explanatory tabs and prompts become calculation-detail and validation-question language.
- CLI combined reports are described as auditable engineering reports.
- Internal explanation metadata keeps the same data shape; only user-visible and developer-facing wording changes.
- Historical design records are retained but neutralized so repository-wide searches do not reveal the removed positioning.
- Source-local identifiers, docstrings, test names, headings, and filenames are renamed. Serialized result fields such as `follow_up_question`, `answer_points`, and `follow_up_ids` remain unchanged because they are part of the output contract and are already neutral.

## Repository Boundary

The cleanup applies to every tracked file and user-visible surface on the current default-branch tree, including historical design records that remain checked out. Existing Git commit objects are not rewritten; changing published history would invalidate commit identities and is outside this documentation change.

## Validation

The change is accepted only when:

1. the full pytest suite passes;
2. tests execute every documented CLI command and compare key numeric values, units, and result classes with expected output;
3. tests cover every scenario in the required matrix, the renamed guide path and headings, and the updated CLI help and Web UI wording;
4. all local Markdown links target existing files;
5. a repository-wide case-insensitive scan of filenames and tracked file contents finds neither of the two user-prohibited Chinese and English terms, while avoiding broad words that are valid capacity-planning vocabulary;
6. `git diff --check` is clean.

After validation, the release step commits the implementation and pushes `main` to `origin`, as explicitly requested by the user. The release is complete only when the local `HEAD` and remote `refs/heads/main` hashes match.
