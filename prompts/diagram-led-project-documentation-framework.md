# Diagram-Led Software Project Documentation Framework

**Version:** 1.1 · **Purpose:** A reusable working-document framework for understanding, designing, performing, verifying and completing an engineering assignment.

## 1. Purpose and operating principles

Use one shared working document for one bounded engineering assignment, whether it is a feature, fix, enhancement, setup, investigation or complete small project. Begin with the assigned work and use the same document to clarify requirements, identify missing inputs, design a solution, perform the work, verify the outcome and establish completion. Clients, managers, architects, developers, testers and operations engineers can use it to understand and review the work. At completion it becomes the record of what was actually delivered.

**One assignment → One working document → One verified deliverable (or defined set of deliverables).**

The framework applies to new development, changes to existing systems, refactoring, infrastructure, data engineering, DevOps, SRE, security, QA, migrations, technical investigations, proofs of concept and operational improvements. An assignment need not involve application code or a deployment. The expected outcome of an investigation may be evidence and a conclusion rather than a running system.

The document guides engineering execution; it does not replace source repositories, executable tests, issue trackers or operational tooling. It is independently usable. Decomposing and coordinating multiple separately assigned tasks and accepting their combined outcome belong outside this framework. Integration with existing components within the current assignment remains in scope.

- **Diagrams first:** Visual models are the primary medium for communicating concepts, structures, relationships, processes, interactions, workflows, state transitions, data movement and infrastructure. Text complements diagrams; it does not routinely restate them.
- **Precision where necessary:** Use text, tables, contracts, code or structured data for information that requires exact wording, values, rules or executable definitions.
- **One common skeleton:** Populate and update relevant sections as work progresses. Do not create a separate document for every phase, discipline or diagram.
- **Progressive elaboration:** Start with the information needed for current work; refine it when decisions are made. Mark unresolved information as TBD, with an owner when known; identify blocking unknowns before proceeding with affected work. Skip irrelevant items; do not invent requirements to fill the template.
- **Proportionality:** Scale the detail to the assignment’s scope, complexity and risk. Preserve the familiar section identifiers; use N/A or omit irrelevant sections. A small assignment may need only a few short sections; a substantial one may need detailed designs and verification.
- **Execution and evidence:** Establish expected deliverables and acceptance criteria before implementation. Use actionable steps and intermediate checks; distinguish plans, assumptions and proposed designs from executed work, observed results and actual implementation. Never report unperformed checks as passed.
- **Single authoritative source:** Link to implementation, schemas, tests, dashboards and configuration rather than copy them into the document. Keep diagrams and supporting specifications consistent with their authoritative sources.
- **Practical scope:** Cover day-to-day delivery and operations. Do not require a retirement or decommissioning phase, an exhaustive governance process, or all diagram types for every project.
- **Shared audience:** Start with business-level context, then expose technical detail only as necessary. Never include credentials, secret values or restricted customer data in a broadly shared document.

## 2. Framework structure: three dimensions only

```mermaid
flowchart TB
    D1["D1 — Lifecycle Phases<br/>When is the information needed?"]
    D2["D2 — Common Content Skeleton<br/>What information is documented?"]
    D3["D3 — Engineering Context & Expression<br/>In what context, depth and form?"]
    DOC["One shared working document<br/>Diagrams supported by precise explanations"]
    D1 --> DOC
    D2 --> DOC
    D3 --> DOC
    DOC --> A["Clients and managers"]
    DOC --> B["Architects and developers"]
    DOC --> C["Testers and operations engineers"]
    classDef phase fill:#dcefe4,stroke:#408262,color:#173b2c
    classDef content fill:#e2edfb,stroke:#507fb8,color:#173b60
    classDef expression fill:#eee5f8,stroke:#8b6eac,color:#42305b
    class D1 phase
    class D2 content
    class D3 expression
```

| Dimension | Function | How to use it |
|---|---|---|
| D1 — Lifecycle Phases | Organizes engineering work over time | Decide which information is needed now and what must be revisited. |
| D2 — Common Content Skeleton | Organizes information within the document | Use the seventeen sections in the project template below. |
| D3 — Engineering Context & Expression | Guides scope, abstraction, artifact and representation | Choose a suitable technical perspective, depth and communication method. |

D3 groups four supporting attributes. They are not mandatory nested hierarchies or additional primary dimensions. A single item can apply to multiple phases or disciplines. Do not generate a Cartesian product of all dimensions.

## 3. D1 — Lifecycle Phases

| ID | Phase | Day-to-day focus | Expected result |
|---|---|---|---|
| P01 | Requirements & Analysis | Understand the problem, scope, actors, business rules and acceptance criteria. | Agreed, testable requirements. |
| P02 | Design | Decide architecture, behavior, data, interfaces, infrastructure and cross-cutting mechanisms. | Sufficient design for the next implementation increment. |
| P03 | Foundation Setup | Prepare repositories, tools, environments, dependencies, quality gates, testing and delivery foundations. | Reproducible working engineering environment. |
| P04 | Development & Integration | Implement the assigned work, integrate it with relevant existing components, review, test and refine. | Working deliverable or evidenced engineering outcome. |
| P05 | Testing & Validation | Verify requirements, failure behavior, quality attributes and release readiness. | Evidence of acceptable behavior; unresolved issues visible. |
| P06 | Deployment | Release, migrate, verify and recover safely if needed. | Operationally verified release. |
| P07 | Operations & Maintenance | Monitor, troubleshoot, maintain, patch and improve the running system. | Sustained service and actionable improvement work. |

```mermaid
flowchart LR
    P1[Requirements] --> P2[Design] --> P3[Setup] --> P4[Development] --> P5[Validation] --> P6[Deployment] --> P7[Operations]
    P5 -. Defects .-> P4
    P4 -. Design changes .-> P2
    P7 -. Enhancements .-> P1
```

These are practical focus areas, not mandatory sequential gates. Testing, security, observability, risk management and documentation begin when relevant and continue across phases. Foundation setup also evolves as implementation progresses. Operational changes can trigger another development cycle.

## 4. D3 — Engineering Context & Expression

### 4.1 Four supporting attributes

| Attribute | Question | Typical values |
|---|---|---|
| Engineering discipline | Whose technical or business perspective? | Business, application/software, data, infrastructure, DevOps, SRE/operations, QA, security. |
| Abstraction level | How much detail is needed? | Conceptual, HLD, LLD, implementation. |
| Artifact type | What kind of engineering output? | Requirement, design model, decision record, specification, plan, procedure, runbook, test case, register, evidence. |
| Representation method | How should it be communicated? | Diagram, concise text, table, code, YAML, JSON, or a link to an authoritative artifact. |

Use these attributes to select suitable content, not to label every paragraph. HLD and LLD express levels of detail, not additional lifecycle phases; both may use the same diagram type at different scales.

### 4.2 Diagram catalog and selection guide

This is the canonical catalog of diagram types. The classification is practical, not a claim that all these diagrams belong to one formal modeling notation.

| ID | Modeling category | Diagram | Use when communicating | Common skeleton sections |
|---|---|---|---|---|
| DG01 | Functional | Use Case Diagram | Actors, system boundary and user-visible capabilities. | S03, S04 |
| DG02 | Structural | Block Diagram | Major system parts, external systems, high-level connections and scope. | S02, S07 |
| DG03 | Structural | Component Diagram | Software modules, services, provided/required interfaces and dependencies. | S08, S09 |
| DG04 | Structural | Class Diagram | Classes, responsibilities, attributes, operations and relationships, where class-based structure matters. | S08 |
| DG05 | Behavioral | Sequence Diagram | Ordered interactions, requests, events, responses and alternative/failure paths. | S09, S11 |
| DG06 | Behavioral | Flowchart | Decisions, branching, validation, error handling and step-by-step logic. | S04, S11, S12–S15 |
| DG07 | Behavioral | Activity Diagram | Business or technical workflows, responsibilities, parallel activities and synchronization. | S03, S04, S11, S12–S15 |
| DG08 | Behavioral | State Diagram | Resource, connection, job or entity states and permitted transitions. | S06, S10, S11 |
| DG09 | Data | Data Flow Diagram (DFD) | Data movement, transformations, external entities, processes and data stores. | S06, S09, S11 |
| DG10 | Data | Entity Relationship Diagram (ERD) | Data entities, relationships, cardinalities and relevant constraints. | S06 |
| DG11 | Deployment | Deployment Diagram | Runtime topology, environments, compute nodes, clusters, networking and placement of software. | S07, S12, S14, S15 |

**Selection rule:** Choose the smallest set of diagrams that answers the reader's questions. Use a flowchart for straightforward branching; use an activity diagram when responsibilities or concurrency matter. Use a sequence diagram for interactions over time and a state diagram for lifecycle transitions. Do not generate overlapping diagrams merely to satisfy a checklist. A use case diagram shows capabilities, not complete requirement statements; an ERD does not replace the exact schema; a deployment diagram does not replace deployment configuration.

### 4.3 Typical modeling needs by engineering context

| Engineering context | Preferred diagrams (as applicable) | Complementary information |
|---|---|---|
| Requirements engineering | Use Case, Activity, Flowchart | Goals, requirement statements, rules and acceptance criteria. |
| High-Level Design (HLD) | Block, Component, Sequence, DFD | Architecture decisions, boundaries, quality attributes and trade-offs. |
| Low-Level Design (LLD) | Class, Sequence, Flowchart, Activity, State | Interface contracts, exact behavior, algorithms and failure policies. |
| Database/data design | ERD, DFD, State where relevant | Field types, constraints, indexes, schemas and retention. |
| Infrastructure design | Deployment, Block | Resource sizing, networking, security boundaries and IaC references. |
| Setup, development and delivery | Flowchart, Activity, Component, Deployment | Commands, prerequisites, versions, configuration and verification. |
| Testing and operations | Sequence, State, Flowchart, Activity, Deployment | Test assertions, thresholds, evidence, runbook steps and ownership. |

### 4.4 Explicit representation policy (applies to every section)

| Prefer diagrams as the primary explanation | Prefer precise supporting representations |
|---|---|
| Overall architecture and system boundaries | Business objectives, rules and priorities — text/table |
| Software structure and dependencies | Requirements, assumptions and constraints — text/table |
| Interactions, workflows and decisions | Architecture decisions and rationale — decision record |
| State transitions and resource lifecycles | API/message contracts and validation rules — specification/schema |
| Data movement and relationships | Exact field definitions, constraints and migrations — schema/table |
| Infrastructure and runtime topology | Configuration, versions, commands and manifests — code/YAML/JSON |
| Functional capabilities and actors | Acceptance criteria, NFR targets, security rules and test assertions — measurable text/table |
| Failure and recovery paths | Retry limits, timeouts, thresholds and recovery commands — precise text/configuration |

When visualizing information, put the relevant diagram before extended explanations. A short title and introductory sentence may precede it. Add only the text necessary to clarify the model, provide precise semantics, record rationale, specify constraints or guide action. If a topic has no meaningful visual structure, use text or a table directly. Do not impose a diagram-to-text ratio, minimum diagram count or mandatory diagram in each section.

### 4.5 Diagram quality and maintenance requirements

For every diagram that is needed:

- Give it a meaningful title and clear scope; use an identifier when referenced elsewhere. Diagram type and abstraction should be obvious or stated.
- Show meaningful names, boundaries, actors, components, relationships and arrow directions. Label important edges with the interaction, dependency or data being conveyed.
- Use consistent names and conventions across models. Prefer clear grouping and restrained colors with a legend when color carries meaning; do not depend on color alone.
- Show relevant alternative paths, errors, retry/timeout behavior, concurrency or state transitions when they affect correctness. Use separate focused diagrams rather than overcrowding a single model.
- Make diagrams readable at normal viewing size. Keep exact values and rules in supporting specifications instead of packing every detail into boxes and arrows.
- Prefer editable, version-controlled diagram source (for example Mermaid, PlantUML or an editable diagram file). Select notation and renderer according to the team's tooling; do not force every diagram into one syntax. Include rendered images where necessary and accessible captions where useful.
- Validate diagram syntax/rendering and check that models agree with requirements, contracts and the current implementation. Distinguish proposed designs from implemented behavior where they differ.
- Reuse or link to an existing authoritative diagram rather than redraw it in multiple sections. Update affected diagrams when requirements or design change.

### 4.6 Example: diagram first, precise details second

*Illustrative pattern only; not a requirement or a proposed architecture for every project.*

```mermaid
sequenceDiagram
    actor Client
    participant API
    participant Queue
    participant Worker
    Client->>API: Submit task
    API->>Queue: Publish task
    alt Publish acknowledged
        Queue-->>API: Acknowledgement
        API-->>Client: Accepted + task ID
        Queue->>Worker: Deliver task
        Worker->>Worker: Execute task
    else Publish fails
        API-->>Client: Submission failed
    end
```

Supporting specification: define the task contract, acknowledgement semantics, failure response, retry and idempotency rules, and acceptance criteria. Record exact values only when agreed. The sequence diagram communicates interaction order; it does not establish delivery guarantees by itself.

## 5. Mapping lifecycle phases to content

The D2 skeleton below is the document's stable information structure. D1 is a guide to when to establish, refine or review that information. This table is a focus guide, not an exclusive ownership or mandatory completion matrix.

| Phase | Establish or refine primarily | Review / update as relevant |
|---|---|---|
| P01 — Requirements & Analysis | S02–S05 | S06, S10, S11, S13 |
| P02 — Design | S06–S11 | S02–S05, S12–S15 |
| P03 — Foundation Setup | S12 | S07–S10, S13–S15 |
| P04 — Development & Integration | S12, S13 | S04–S11, S14, S15 |
| P05 — Testing & Validation | S13 | S04, S05, S09–S12, S14, S15 |
| P06 — Deployment | S14 | S07, S10, S12, S13, S15 |
| P07 — Operations & Maintenance | S15 | S05–S14 when affected by incidents or changes |

S01 (control), S16 (risks) and S17 (traceability) are maintained throughout. Other sections may also be updated in any phase. For example, operational requirements are identified in P01, designed in P02, instrumented in P03/P04, validated in P05 and used in P07.

---

## 6. D2 — Common Project Document Template

**Usage:** Copy this section into the Markdown document for the assigned work, retain the section IDs for stable references, and apply the representation policy above. Replace prompts with actual assignment-specific content. Use the same document from initial clarification to completion. The headings are a reusable skeleton, not a demand for seventeen fully populated sections. Use HLD and LLD subheadings where useful. Mark applicable but unresolved information TBD; mark irrelevant information N/A or omit the irrelevant section. Reference existing authoritative requirements, designs and procedures rather than restating them.

# [Assignment / Project Name] — Common Working Document

### S01 — Document Control

| Field | Value |
|---|---|
| Assignment / project | [Name and work reference, if available] |
| Owner / contributors | [Roles or names] |
| Version / last updated | [Version, date] |
| Current phase(s) / status | [P01–P07, status] |
| Review / approval | [Relevant reviewers and state] |
| Source links | [Assignment source, repository, issue tracker, supporting artifacts] |
| Applicable baseline | [Existing version/environment; accepted result when available] |

Record meaningful revisions and approvals only as required by the team. A short change history is sufficient; a formal approval for every update is not required.

### S02 — Introduction & Scope

**Visual lead:** System context or block diagram showing the system boundary, users and external systems when relevant.

Capture the assignment, problem, purpose, audience, current state (if any), target outcome, in-scope and out-of-scope work, assumptions, dependencies, constraints and essential terminology. Identify expected deliverables, required inputs, access, resources and prerequisites. Distinguish confirmed facts from assumptions. Record missing information, its source or owner when known, and whether it blocks the work. Establish enough clarity to start the next safe step; do not require every later decision to be known upfront.

| Readiness item | Required input / state | Available, missing or N/A | Source / action if missing |
|---|---|---|---|
| [Input, access or prerequisite] | [What is needed] | [State] | [Reference or action] |

For existing systems, establish the affected baseline, current behavior and intended change; identify affected components, compatibility constraints and behavior that must be preserved. For new work, describe the proposed target and applicable existing boundaries.

### S03 — Business Goals & Client Requirements

**Visual lead:** Use case or activity diagram for actor interactions and the business workflow; show current/target workflows when the distinction matters.

Capture stakeholders, business objectives, expected outcomes, business rules, priorities, success measures and client requirements. Use stable IDs (e.g. BR-01) and explicit decisions where needed. For technical assignments without a direct business requirement, state the engineering objective and source of the assignment; do not manufacture business goals.

### S04 — Functional Requirements

**Visual lead:** Use case diagram for capability scope; flowchart or activity diagram for complex business logic. Reference S11 for detailed behavioral models.

Specify each required behavior, actor/trigger, inputs, expected output, validation, business rules, relevant exceptions and acceptance criteria. Record priority and requirement source. Assign stable IDs (e.g. FR-01). Keep contract details in S09 and avoid choosing implementation mechanisms unless they are explicit constraints. For investigation or setup work, specify required capabilities, questions to answer or observable outputs as appropriate. Distinguish requirements (what must be satisfied), constraints (limits), design decisions (how), deliverables (outputs), acceptance criteria (conditions for success) and evidence (observed proof). Define criteria before verification; revise them only with an explicit reason and appropriate agreement.

### S05 — Non-Functional Requirements

**Preferred representation:** Measurable requirements table; diagrams only when they clarify scope or boundaries.

Capture relevant performance, capacity, scalability, availability, reliability, security, privacy, usability, maintainability and compliance targets. Specify measurement conditions and acceptance criteria. Distinguish desired targets from validated results. Use IDs (e.g. NFR-01); link implementation mechanisms in S07/S10 and verification in S13.

| ID | Requirement / target | Measurement conditions | Acceptance / evidence reference |
|---|---|---|---|
| [NFR-ID] | [Measurable target] | [Conditions] | [Test or monitoring reference] |

### S06 — Data & Domain Model

**Visual lead:** ERD for entity relationships; DFD for data movement and transformations; state diagram for domain lifecycles where useful.

Capture domain concepts, entity definitions, cardinality, identifiers, ownership, schemas, validation, storage, consistency, classification and retention. Include exact schema/index/migration references as required. Separate conceptual models from implementation schemas when both are necessary.

### S07 — Architecture Overview & Design Decisions

**Visual lead:** HLD block diagram with major components, boundaries and external dependencies. Include or reference deployment topology if necessary.

Explain architecture principles, selected technologies, quality-attribute mechanisms and trade-offs. Use concise decision records for significant choices: context, options, decision, rationale and consequences. Reference affected requirements. For changes to existing systems, compare current and target design where relevant and record impact, compatibility and trade-offs. Distinguish proposed design from implemented design. Do not duplicate component or workflow details from S08/S11.

### S08 — Component Architecture

**Visual lead:** Component diagrams for modules/services and dependencies; class diagrams only where class/object structure matters. Use separate focused HLD or LLD views as appropriate.

Define responsibilities, ownership, dependencies, internal boundaries, code organization and extension points. Link interfaces to S09 and behavior to S11. For existing systems, identify changed and unaffected components where necessary. Include only implementation detail required for execution or review.

### S09 — Interface & Integration Specifications

**Visual lead:** Sequence or component diagram for interaction boundaries; DFD when data exchange or transformation is central.

Specify API, event, queue, external system and internal contracts: operations, message/payload schema, protocol, authentication, authorization, errors, timeouts, compatibility, correlation and delivery/idempotency semantics where applicable. Link authoritative OpenAPI, AsyncAPI, schemas or interface definitions if available. Never infer guarantees from arrows alone. For changes to existing interfaces, specify compatibility and migration implications. This section concerns interactions required by the current assignment, not orchestration of separately assigned work.

### S10 — Cross-Cutting Concerns

**Visual lead:** Select focused diagrams for cross-component mechanisms: e.g. sequence diagrams for authentication, state diagrams for connection management, DFDs for sensitive data, or block diagrams for observability.

Capture applicable security, access control, configuration, secrets, error handling, retries, timeouts, logging, metrics, tracing, auditing, health checks, reliability and resource management. State exact policies, limits and conventions; link NFRs and tests. Describe the mechanism here and operational usage in S15.

### S11 — Behavioral Models

**Visual lead:** Sequence diagrams for interactions; flowcharts for decisions; activity diagrams for workflows/concurrency; state diagrams for lifecycle behavior. Choose only the models that answer real questions.

Cover important happy paths, alternatives, failure/recovery paths and state transitions. Document triggers, guards, terminal states, side effects and failure policies that diagrams cannot express precisely. Reference requirements, component responsibilities and contracts rather than duplicate them. When changing behavior, show the existing and intended behavior if the difference is significant.

### S12 — Foundation Setup & Development

**Visual lead:** Setup or delivery workflow, environment topology and component dependency diagram where useful.

Use this section as the actionable execution plan and working record for the assignment. Include only relevant foundation and implementation information. The following subheadings are optional aids within S12, not additional mandatory sections.

- **Prerequisites and required inputs:** Reference S02 readiness items; confirm what is needed for the next step.
- **Environment and tooling:** Repository layout, access, runtime, pinned tools, dependencies, configuration, coding standards, linting/formatting, testing foundation, CI and infrastructure setup as relevant.
- **Implementation strategy:** Approach, boundaries, sequence, assumptions, safety considerations and expected outputs. For investigations, state the method and evidence to collect.
- **Ordered implementation steps and intermediate checks:** Specify actions, inputs, commands or links, expected outputs and how to confirm each step worked.
- **Expected and actual deliverables:** Link code, configurations, infrastructure changes, reports, scripts, tests or other outputs.
- **Progress, blockers and deviations:** Record actual execution state, material changes to the plan and their rationale; update affected designs and tests.

| Step ID | Action / command / reference | Input / prerequisite | Expected output | Intermediate check | Status / actual result |
|---|---|---|---|---|---|
| [STEP-01] | [Action] | [Input] | [Output] | [How to verify] | [Planned / actual] |

These are steps within one assignment, not a register of separate project tasks. Link authoritative scripts, pipelines and implementation artifacts. Intermediate checks help catch errors early; they do not replace acceptance verification in S13.

### S13 — Verification & Validation

**Visual lead:** Test workflow, scenario sequence diagrams or a flowchart of readiness gates where useful. Prefer tables for exact assertions and results.

Define the verification strategy for the current assignment early and refine it as work progresses. Specify test levels, preconditions, environments, test data, requirement coverage and applicable acceptance criteria. Select functional, component, contract, integration with existing dependencies, end-to-end, performance, security, failure/recovery and regression checks as appropriate. For non-code work, use inspections, demonstrations, reproducibility checks or evidence-based review where suitable. Do not require every test type for every assignment.

| Check ID | Requirement / criterion | Scenario and preconditions | Expected result | Actual result | Status | Evidence / tested baseline |
|---|---|---|---|---|---|---|
| [CHK-01] | [ID or link] | [Setup, action, conditions] | [Assertion] | [Observed outcome or —] | Not run | [Test run, version or link] |

Use Pass, Fail, Blocked, Not run or N/A; give the reason for N/A. Record actual results and link evidence, including the relevant version/configuration/environment. Re-run affected checks after changes; an earlier pass does not establish success for a changed baseline. Keep failed and deferred checks visible; an explicitly authorized exception is not a pass.

**Definition of Done (tailor to the assignment):**

- [ ] Agreed scope and required deliverables are satisfied; investigation outcomes are evidenced where applicable.
- [ ] Applicable acceptance criteria are verified and results recorded.
- [ ] Required failure, recovery, security and regression checks are completed as applicable.
- [ ] Blocking defects are resolved; exceptions and residual risks are explicitly recorded and accepted by the appropriate authority when required.
- [ ] The working document reflects actual implementation, decisions and evidence.
- [ ] Applicable deployment, operational readiness, review and handover requirements are met.

Distinguish implementation complete, verification complete and accepted/handed over when these are separate states. Do not declare the assignment complete when mandatory conditions remain unfulfilled. Combined acceptance of multiple separately assigned tasks is outside this framework.

### S14 — Deployment

**Visual lead:** Deployment diagram for target environments and a release/rollback flowchart when helpful.

Describe runtime topology, deployment prerequisites, artifact versions, environment promotion, provisioning, migration, release strategy, verification, rollback/recovery and handover. Use executable commands or authoritative pipeline/IaC links, with expected results and actions on failure. Do not duplicate topology if S07 already contains the authoritative view. If no deployment is required for the assignment, mark this section N/A or reference the applicable existing release procedure. Record actual deployment results separately from plans.

### S15 — Operations & Maintenance

**Visual lead:** Operational topology, telemetry flow, incident workflow or resource state diagram when relevant.

Capture service ownership, monitoring, SLIs/SLOs where applicable, dashboards, actionable alerts, incident handling, troubleshooting, support, backup/restore, patching, capacity and improvement work. Specify actual thresholds, escalation paths, recovery targets and runbook links. Keep current operational procedures accessible and validated. Link back to S05 and S10 instead of redefining design policies. Record only the operational impact, maintenance or handover needed for this assignment; no independent operations plan is required for work that does not change operational behavior.

### S16 — Risks & Mitigations

**Preferred representation:** Risk table; add a fault or dependency model only when it improves understanding.

| ID | Risk / impact | Mitigation or contingency | Owner / status |
|---|---|---|---|
| [R-ID] | [Potential issue] | [Action] | [Owner and state] |

Track material business, technical, delivery, security and operational risks. Separate unresolved risks from known defects or decisions.

### S17 — Traceability

**Preferred representation:** Links and a compact mapping table; a relationship diagram only when dependencies are difficult to understand.

Connect business requirements, functional/non-functional requirements, relevant designs, implementation artifacts and tests where useful. Use stable IDs and source references rather than duplicating content. Traceability is many-to-many; do not force a linear chain or require every row to link to every artifact type.

| Requirement ID | Design / model reference | Implementation reference | Verification / status |
|---|---|---|---|
| [FR/NFR-ID] | [Section/diagram/decision] | [PR/code/config/task] | [Test/evidence] |

---

## 7. Everyday usage and review

1. Receive the assignment and establish the problem, intended outcome, scope, prerequisites and missing information in S02–S05.
2. Establish acceptance criteria and the initial verification strategy; create the smallest set of diagrams needed to explain the solution.
3. Record exact rules, contracts, decisions and constraints. For existing systems, establish the affected baseline and change impact.
4. Prepare and perform the ordered steps in S12, running intermediate checks and updating the document as the work progresses.
5. Verify the assignment in S13; record actual results, evidence, unresolved issues and applicable deployment/handover information.
6. Evaluate the Definition of Done and review the same document against the actual delivered outcome. Do not regenerate a separate completion document for the assignment.

Before considering a section adequate for its current purpose, check that the relevant diagram communicates the essential model, the supporting information is precise, unresolved questions are visible, and links and models agree with the latest confirmed requirements or implementation. A text-only section is acceptable when a diagram would add no clarity.

**Framework boundary:** Three primary dimensions, seven lifecycle phases, seventeen content sections, eleven diagram types and one working document per bounded assignment. Use the document to perform and verify work. Multi-task decomposition, dependency scheduling, combined acceptance and project-wide consolidation are outside its responsibility. The diagram catalog is a selection guide, not a mandatory deliverable list.
