# Project Engineering & Delivery Framework

**Version:** 1.1 · **Purpose:** A reusable upper-level framework for organizing a large engineering requirement into manageable assignments, coordinating their delivery, integrating and validating their combined outcome, and consolidating the final project document.

**Companion:** [Diagram-Led Software Project Documentation Framework](diagram-led-project-documentation-framework.md), version 1.1.

## 1. Purpose and scope

Use this framework when a software project, service or substantial change cannot be completed as a single manageable task. It organizes the work above the individual-document level: define the overall outcome, establish shared design, decompose requirements, execute tasks, validate their interactions, verify the whole system and consolidate the results into one final document.

**One large requirement → Multiple assignments → Integration → Whole-project validation → One final document.**

Use the companion framework to perform each individual task. It provides the familiar working document for understanding, designing, implementing, verifying and completing that assignment. This upper-level framework owns the relationships between tasks, combined acceptance and final consolidation. It does not introduce a new task template or a fourth documentation dimension. Integration assignments and the final project document may reuse the same S01–S17 skeleton to preserve familiarity; the multi-task planning and acceptance rules are defined here, not in the companion framework.

Use the term **project** for the overall bounded unit of delivery; it may be a service, application, subsystem or change to an existing system. Use only the folders and documents relevant to that scope. This is a documentation organization, not a mandatory source-code repository layout or a replacement for executable tests, issue tracking or CI/CD.

## 2. Relationship between the two frameworks

```mermaid
flowchart TB
    A["Project Engineering & Delivery Framework<br/>Organizes work across the project"]
    B["Diagram-Led Software Project Documentation Framework<br/>Guides execution of one assigned piece of work"]
    A --> C["Project definition, design and work decomposition"]
    A --> T["Individual tasks"]
    A --> I["Integration work"]
    A --> F["Final project document"]
    B --> T
    B --> I
    B --> F
    classDef upper fill:#eee5f8,stroke:#8b6eac,color:#42305b
    classDef lower fill:#e2edfb,stroke:#507fb8,color:#173b60
    class A upper
    class B lower
```

| Framework | Governs | Main question |
|---|---|---|
| Project Engineering & Delivery Framework | Work decomposition, document organization, dependencies, integration, validation and consolidation | How do we deliver the whole project through connected units of work? |
| Diagram-Led Software Project Documentation Framework | Assignment clarification, design, actionable implementation, local verification and completion using one document | How do we perform and verify this assigned work? |

## 3. Standard project documentation folder structure

```text
project-name/
│
├── 00-framework/
│   ├── diagram-led-project-documentation-framework.md
│   └── project-engineering-and-delivery-framework.md
│
├── 01-project-definition/
│   ├── introduction-and-scope.md
│   ├── business-requirements.md
│   ├── functional-requirements.md
│   ├── non-functional-requirements.md
│   └── project-acceptance-criteria.md
│
├── 02-project-design/
│   ├── high-level-design.md
│   └── low-level-design.md
│
├── 03-work-decomposition/
│   ├── task-decomposition-and-dependencies.md
│   └── execution-and-integration-plan.md
│
├── 04-tasks/
│   ├── TASK-001-task-name.md
│   ├── TASK-002-task-name.md
│   └── TASK-003-task-name.md
│
├── 05-integrations/
│   ├── INT-001-integration-name.md
│   └── INT-002-integration-name.md
│
├── 06-project-validation/
│   └── project-verification-and-validation.md
│
├── 07-deployment/
│   └── deployment-and-recovery.md
│
├── 08-operations-and-maintenance/
│   └── operations-and-maintenance.md
│
├── 09-governance-and-traceability/
│   └── governance-and-traceability.md
│
└── 10-final-documentation/
    └── final-project-document.md
```

The task and integration names and counts are illustrative placeholders. Create entries as the project needs them. Diagrams may be embedded as Mermaid or linked to editable sources; create supporting folders only when actual artifacts require them. Folder numbering is for navigation, not a mandatory execution order.

## 4. Responsibility of the working documents

| Folder / document | Required information |
|---|---|
| 00 — Framework | The two reusable frameworks. Keep their rules separate from project-specific facts. |
| 01 — Introduction and scope | Problem, purpose, system boundary, stakeholders, assumptions, constraints, dependencies and exclusions. |
| 01 — Business requirements | Business goals, expected outcomes, business rules, priorities and requirement sources. |
| 01 — Functional requirements | Required system behaviors, inputs, outputs, exceptions and requirement-level acceptance criteria. |
| 01 — Non-functional requirements | Measurable quality attributes, measurement conditions and acceptance thresholds. |
| 01 — Project acceptance criteria | Overall success conditions, required validation evidence and release acceptance conditions. Reference requirement-level criteria rather than duplicate them. |
| 02 — High-level design | System context, architecture, boundaries, major components, external dependencies, shared quality mechanisms and significant decisions. |
| 02 — Low-level design | Shared detailed design, cross-task contracts, data models, behaviors and policies. Link task-local LLD rather than copy it. |
| 03 — Task decomposition and dependencies | Requirement-to-task mapping, task register, scopes, deliverables, dependencies, status and dependency diagrams. |
| 03 — Execution and integration plan | Dependency-driven execution order, parallel work, integration groups, milestones, readiness gates and validation schedule. |
| 04 — Individual tasks | One familiar S01–S17 working document per task, used from assignment through verified completion. |
| 05 — Integrations | One document per meaningful integration assignment; reuse S01–S17 as applicable. Shared behavior, contracts, failure paths and combined verification. |
| 06 — Project verification and validation | Whole-project test strategy, coverage, test scenarios, regression, results, unresolved defects and final acceptance decision. |
| 07 — Deployment and recovery | Target topology, prerequisites, release procedure, migration, deployment checks, rollback and recovery. |
| 08 — Operations and maintenance | Operational ownership, readiness, monitoring, alerting, troubleshooting, maintenance and runbook references. |
| 09 — Governance and traceability | Cross-document requirement coverage, decision and risk registers, changes, exceptions and overall completion status. |
| 10 — Final project document | One consolidated S01–S17 document of the implemented and validated project at the accepted baseline. |

The focused working documents do not each require the seventeen-section skeleton. Reuse the familiar skeleton for individual task documents, integration assignments and the final project document; populate only applicable sections. Avoid duplicate design descriptions, requirement statements and verification results; link to their authoritative source. Keep project-level requirements and shared contracts authoritative in their working sources during delivery, and define task-local detail in the task document. After acceptance, the final document is the primary entry point for the accepted project baseline; detailed evidence and executable artifacts remain authoritative at their sources.

## 5. Project execution workflow

```mermaid
flowchart TB
    R["Define project requirements and acceptance criteria"] --> D["Establish sufficient shared design"]
    D --> W["Decompose work and identify dependencies"]
    W --> T1["TASK-001<br/>Document, implement, verify"]
    W --> T2["TASK-002<br/>Document, implement, verify"]
    W --> T3["TASK-003<br/>Document, implement, verify"]
    T1 --> I1["INT-001<br/>Combined validation"]
    T2 --> I1
    T2 --> I2["INT-002<br/>Combined validation"]
    T3 --> I2
    I1 --> V["Whole-project verification and validation"]
    I2 --> V
    V --> G{"Required acceptance criteria satisfied?"}
    G -->|No| C["Correct affected requirements, designs or tasks"]
    C --> W
    G -->|Yes| F["Deployment verification and operational readiness<br/>as applicable to the delivery scope"]
    F --> O["Consolidate final project document"]
    classDef task fill:#e2edfb,stroke:#507fb8,color:#173b60
    classDef integration fill:#fff0d8,stroke:#b7791f,color:#69420d
    classDef validation fill:#dcefe4,stroke:#408262,color:#173b2c
    class T1,T2,T3 task
    class I1,I2 integration
    class V,F,O validation
```

This is a logical workflow, not a waterfall prescription. Plan and write tests early; refine design and setup while developing; integrate as soon as dependencies are ready; maintain traceability and risks throughout. Deployment and operational planning begin before release. The same task may participate in multiple integration groups.

## 6. Work decomposition and task management

Decompose the project into meaningful, bounded engineering outcomes. A task should have a clear responsibility, inputs, expected deliverable and testable acceptance criteria. Identify what must be decided centrally (shared contracts, constraints and architecture) versus what the assigned engineer can decide locally. Define enough shared design to begin work without attempting to finish every task-local design upfront. Avoid both oversized tasks and administrative fragmentation. A requirement can map to multiple tasks, and a task can satisfy multiple requirements. Do not assume a task corresponds to a component or microservice.

Maintain this compact register in `03-work-decomposition/task-decomposition-and-dependencies.md`:

| Task ID / link | Requirement IDs | Scope / deliverable | Depends on | Status | Owner (if assigned) |
|---|---|---|---|---|---|
| TASK-001 | FR-001 | [Bounded deliverable] | — | Planned | [Role/name] |
| TASK-002 | FR-002, NFR-001 | [Bounded deliverable] | TASK-001 | Planned | [Role/name] |

Use a dependency diagram when it improves comprehension. Dependencies represent real prerequisites, not the numerical order of IDs. Resolve circular prerequisites by redefining boundaries, establishing a shared contract, or decomposing work differently. Record unknown inputs and blockers rather than inventing them.

### 6.1 Task assignment readiness

Before assigning a task, establish its objective, scope, linked requirements, expected deliverable, acceptance criteria, dependencies and available inputs. Identify unresolved inputs and blockers; a task may begin with clarification or investigation if that is its agreed scope. A planned task need not have all design details decided before assignment.

### 6.2 Individual task document

Each `TASK-xxx-task-name.md` uses the companion Diagram-Led Project Documentation Framework. The engineer opens this one working document to understand, design, implement, verify and complete the assignment. Retain the familiar S01–S17 identifiers; mark N/A or omit irrelevant sections. The cross-task references below are requirements of this upper-level framework when used in a larger project, not mandatory fields for independently using the companion framework.

| Existing section | Task-specific usage |
|---|---|
| S01–S05 | Task identity, parent project, scope, linked parent requirements and task acceptance criteria. |
| S06–S11 | Task-local data, design, interfaces, concerns and behavior; link shared design and contracts. |
| S12 | Prerequisites, relevant task dependencies, actionable implementation steps, intermediate checks, deliverables and progress. |
| S13 | Task-specific checks, results, evidence, tested baseline and Definition of Done. |
| S14–S15 | Task-specific deployment and operational implications where applicable. |
| S16–S17 | Risks, blockers and links from requirements to implementation and verification. |

A task is ready for integration when its agreed deliverable exists, required local checks pass, evidence is recorded, and blocking issues are resolved. Record any deferred or waived criteria explicitly; only an authorized exception can substitute for a mandatory pass. Task readiness is not proof of complete project acceptance.

Keep planned, ready, in progress, blocked, locally verified and accepted states distinguishable in the task register. Do not equate a locally verified task with a verified integration. Maintain the register as an index of work, not a second copy of each task document.

## 7. Integration management

Define integrations by meaningful shared behaviors, interfaces, workflows, contracts or cross-cutting quality requirements. Do not create an integration document for every possible task combination. Integrate incrementally and keep earlier validated behavior under regression tests.

Maintain the integration register inside `03-work-decomposition/execution-and-integration-plan.md`:

| Integration ID / link | Participating tasks | Shared behavior / requirements | Prerequisites | Status |
|---|---|---|---|---|
| INT-001 | TASK-001, TASK-002 | [Interaction or shared outcome] | [Required artifacts/contracts] | Planned |
| INT-002 | TASK-002, TASK-003 | [Interaction or shared outcome] | [Required artifacts/contracts] | Planned |

Each `INT-xxx-integration-name.md` treats the integration itself as a bounded engineering assignment and reuses the S01–S17 companion skeleton. The upper-level framework specifies which tasks must work together and how combined acceptance is managed. In S02 identify the integration boundary and participants; in S09/S11 model shared contracts, interactions and failure paths; in S12 record integration prerequisites and steps; in S13 specify combined checks and evidence; in S17 link task IDs and parent requirement IDs. Other sections are populated only as relevant.

An integration is accepted when participating artifacts are identified, shared behavior satisfies its acceptance criteria, applicable failure/recovery and regression checks pass, and evidence is recorded. Task-level test success alone is insufficient.

## 8. Three levels of verification and validation

```mermaid
flowchart LR
    T["Task-level checks<br/>Individual deliverable"] --> I["Integration-level checks<br/>Shared behavior"]
    I --> P["Project-level checks<br/>Complete outcome"]
    T -. Evidence .-> P
    P -. Regression / defects .-> T
    P -. Regression / defects .-> I
    classDef task fill:#e2edfb,stroke:#507fb8,color:#173b60
    classDef integration fill:#fff0d8,stroke:#b7791f,color:#69420d
    classDef validation fill:#dcefe4,stroke:#408262,color:#173b2c
    class T task
    class I integration
    class P validation
```

| Scope | What must be demonstrated | Documentation location |
|---|---|---|
| Task | The individual deliverable meets its assigned scope and acceptance criteria. | S13 of task document |
| Integration | Participating tasks and components interact correctly, including relevant failure paths and shared quality requirements. | S13 of integration document |
| Project | The assembled project meets the original business, functional, non-functional and overall acceptance criteria. | `06-project-validation/project-verification-and-validation.md` |

These are validation scopes, not replacements for unit, component, contract, integration, system or end-to-end test types. Select applicable test types at each scope. Establish whole-project acceptance criteria during definition, not after implementation.

Use the following verification record structure within the relevant document:

| Check ID | Requirement / criterion reference | Scenario and conditions | Expected result | Actual result | Status | Evidence / tested baseline |
|---|---|---|---|---|---|---|
| [Check ID] | [IDs] | [Setup, action, conditions] | [Assertion] | [Observed outcome or —] | Not run | [Test run, build, environment or link] |

Track planned versus observed results, including unresolved failures. Use Pass, Fail, Blocked, Not run or N/A, with reasons for N/A. When a check fails, identify affected requirements, tasks and integrations; correct the responsible work and revalidate affected scopes. Reuse relevant local evidence by reference, but do not assume that passing local checks proves combined behavior. Re-run affected checks when requirements, contracts, dependencies or implementation change. A previous pass is not sufficient evidence for an incompatible new baseline. Release acceptance requires all mandatory criteria to pass or a specifically authorized exception to be recorded; exceptions remain visible and are not reported as passes.

## 9. Deployment, operations and cross-project control

Keep the deployment, operations and governance material in one focused document per concern as defined in Section 4. Do not create separate files for every deployment step, dashboard, decision or risk by default. Reference executable procedures, pipelines, runbooks and evidence in their authoritative locations.

Maintain a compact traceability matrix and material decision, change and risk records in `09-governance-and-traceability/governance-and-traceability.md`:

| Requirement ID | Design / contract reference | Task IDs | Integration IDs | Verification / evidence | Status |
|---|---|---|---|---|---|
| [BR/FR/NFR ID] | [Link] | [IDs] | [IDs, if relevant] | [Check IDs / links] | [State] |

Use stable identifiers such as BR-001, FR-001, NFR-001, TASK-001 and INT-001. Qualify local check IDs by their owning document to avoid ambiguity. Traceability is many-to-many; not every requirement requires an integration. Record a meaningful validation route for each applicable requirement. Update the affected documents and traceability when scope or design changes.

## 10. Final project documentation

After the relevant work is implemented, validated and accepted at a defined delivery baseline, consolidate the project into `10-final-documentation/final-project-document.md` using the companion framework's unchanged S01–S17 skeleton. For incremental releases, update the final document at each accepted baseline rather than waiting for the entire product lifecycle to end.

| Final document section | Principal working sources |
|---|---|
| S01 — Document Control | Baseline version, ownership, acceptance and source links |
| S02 — Introduction & Scope | 01-project-definition |
| S03 — Business Goals & Client Requirements | 01-project-definition |
| S04 — Functional Requirements | 01-project-definition |
| S05 — Non-Functional Requirements | 01-project-definition |
| S06 — Data & Domain Model | 02-project-design; relevant tasks and integrations |
| S07 — Architecture Overview & Design Decisions | 02-project-design; accepted decisions |
| S08 — Component Architecture | 02-project-design; relevant task designs |
| S09 — Interface & Integration Specifications | 02-project-design; task and integration contracts |
| S10 — Cross-Cutting Concerns | Shared design; applicable tasks and integrations |
| S11 — Behavioral Models | Accepted project, task and integration diagrams |
| S12 — Foundation Setup & Development | 03-work-decomposition; 04-tasks; 05-integrations |
| S13 — Verification & Validation | 06-project-validation; linked task and integration results |
| S14 — Deployment | 07-deployment |
| S15 — Operations & Maintenance | 08-operations-and-maintenance |
| S16 — Risks & Mitigations | 09-governance-and-traceability; residual task risks |
| S17 — Traceability | 09-governance-and-traceability |

The final document is a curated, diagram-led account of the actual project, not a concatenation of all working files. Include the information necessary to understand, maintain and operate the accepted baseline. Link detailed local decisions, test evidence and implementation artifacts instead of reproducing them. Clearly distinguish implemented, validated, planned and deferred work; never present an unperformed check as successful.

Working documents remain the source of detailed execution history. After acceptance, the final document becomes the primary entry point for understanding the current project. Keep it current as changes are accepted; preserve previous baselines in version control and avoid maintaining conflicting copies of the same facts.

## 11. Everyday usage and completion

| Current activity | Open first |
|---|---|
| Establish project scope and requirements | 01-project-definition, relevant file |
| Understand or change shared architecture | 02-project-design, HLD or LLD |
| Determine what to work on next | 03-work-decomposition |
| Design, implement or check one task | The corresponding TASK document |
| Integrate or validate multiple tasks | The corresponding INT document |
| Validate the complete project | Project verification and validation document |
| Deploy or operate the project | Deployment or operations document |
| Understand an accepted project | Final project document |

A delivery baseline is complete when:

- [ ] Overall requirements and acceptance criteria are agreed and covered by the completed work.
- [ ] Required tasks have verified deliverables and recorded local acceptance evidence.
- [ ] Required integrations have recorded combined acceptance evidence.
- [ ] Whole-project verification confirms the overall outcome at the accepted baseline.
- [ ] Mandatory failures and blockers are resolved, or specifically authorized exceptions are recorded; exceptions are not passes.
- [ ] Applicable deployment verification, operational readiness and handover conditions are met.
- [ ] Traceability and remaining risks are recorded, and the final project document reflects the actual accepted state.

Distinguish N/A from unfinished work. Maintain one final document per project rather than creating a new consolidated document for every change. For a single manageable assignment, use the companion framework alone; this upper-level folder structure is unnecessary.

**Framework boundary:** Two reusable framework documents; one familiar documentation skeleton; focused working documents for decomposition and delivery; one final project document per project, maintained across accepted baselines. Keep this hierarchy shallow. Add further document types or levels only when actual project complexity demonstrates a need.
