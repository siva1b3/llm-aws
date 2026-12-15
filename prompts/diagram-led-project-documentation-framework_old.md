# Diagram-Led Software Project Documentation Framework

**Version:** 1.0 · **Purpose:** A reusable framework and common project document template for everyday software engineering.

## 1. Purpose and operating principles

Maintain one shared project document that clients, managers, architects, developers, testers and operations engineers can use throughout requirements, design, implementation, deployment and routine operations. The document is a common source of project knowledge, not a substitute for the source repository, issue tracker, test suite or operational tooling.

- **Diagrams first:** Visual models are the primary medium for communicating concepts, structures, relationships, processes, interactions, workflows, state transitions, data movement and infrastructure. Text complements diagrams; it does not routinely restate them.
- **Precision where necessary:** Use text, tables, contracts, code or structured data for information that requires exact wording, values, rules or executable definitions.
- **One common skeleton:** Populate and update relevant sections as work progresses. Do not create a separate document for every phase, discipline or diagram.
- **Progressive elaboration:** Start with the information needed for current work; refine it when decisions are made. Mark unresolved information as TBD, with an owner when known. Skip irrelevant items; do not invent requirements to fill the template.
- **Single authoritative source:** Link to implementation, schemas, tests, dashboards and configuration rather than copy them into the document. Keep diagrams and supporting specifications consistent with their authoritative sources.
- **Practical scope:** Cover day-to-day delivery and operations. Do not require a retirement or decommissioning phase, an exhaustive governance process, or all diagram types for every project.
- **Shared audience:** Start with business-level context, then expose technical detail only as necessary. Never include credentials, secret values or restricted customer data in a broadly shared document.

## 2. Framework structure: three dimensions only

```mermaid
flowchart TB
    D1["D1 — Lifecycle Phases<br/>When is the information needed?"]
    D2["D2 — Common Content Skeleton<br/>What information is documented?"]
    D3["D3 — Engineering Context & Expression<br/>In what context, depth and form?"]
    DOC["One shared project document<br/>Diagrams supported by precise explanations"]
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
| P04 | Development & Integration | Implement, integrate, review, test and refine the system incrementally. | Working, integrated increment. |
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

**Usage:** Copy this section into a new project's Markdown document, retain the section IDs for stable references, and apply the representation policy above. The prompts are guidance; replace them with actual project-specific content. The headings are a reusable skeleton, not a demand for seventeen fully populated sections before work begins. Use HLD and LLD subheadings within a section when useful, without duplicating the rest of the document.

# [Project Name] — Common Project Document

### S01 — Document Control

| Field | Value |
|---|---|
| Project | [Name] |
| Owner / contributors | [Roles or names] |
| Version / last updated | [Version, date] |
| Current phase(s) / status | [P01–P07, status] |
| Review / approval | [Relevant reviewers and state] |
| Source links | [Repository, issue tracker, supporting artifacts] |

Record meaningful revisions and approvals only as required by the team. A short change history is sufficient; a formal approval for every update is not required.

### S02 — Introduction & Scope

**Visual lead:** System context or block diagram showing the system boundary, users and external systems when relevant.

Capture the problem, purpose, audience, in-scope and out-of-scope work, assumptions, dependencies, constraints and essential terminology. Distinguish confirmed facts from assumptions.

### S03 — Business Goals & Client Requirements

**Visual lead:** Use case or activity diagram for actor interactions and the business workflow; show current/target workflows when the distinction matters.

Capture stakeholders, business objectives, expected outcomes, business rules, priorities, success measures and client requirements. Use stable IDs (e.g. BR-01) and explicit decisions where needed.

### S04 — Functional Requirements

**Visual lead:** Use case diagram for capability scope; flowchart or activity diagram for complex business logic. Reference S11 for detailed behavioral models.

Specify each required behavior, actor/trigger, inputs, expected output, validation, business rules, relevant exceptions and acceptance criteria. Record priority and requirement source. Assign stable IDs (e.g. FR-01). Keep contract details in S09 and avoid choosing implementation mechanisms unless they are explicit constraints.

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

Explain architecture principles, selected technologies, quality-attribute mechanisms and trade-offs. Use concise decision records for significant choices: context, options, decision, rationale and consequences. Reference affected requirements. Do not duplicate component or workflow details from S08/S11.

### S08 — Component Architecture

**Visual lead:** Component diagrams for modules/services and dependencies; class diagrams only where class/object structure matters. Use separate focused HLD or LLD views as appropriate.

Define responsibilities, ownership, dependencies, internal boundaries, code organization and extension points. Link interfaces to S09 and behavior to S11. Include only implementation detail required for development or review.

### S09 — Interface & Integration Specifications

**Visual lead:** Sequence or component diagram for interaction boundaries; DFD when data exchange or transformation is central.

Specify API, event, queue, external system and internal contracts: operations, message/payload schema, protocol, authentication, authorization, errors, timeouts, compatibility, correlation and delivery/idempotency semantics where applicable. Link authoritative OpenAPI, AsyncAPI, schemas or interface definitions if available. Never infer guarantees from arrows alone.

### S10 — Cross-Cutting Concerns

**Visual lead:** Select focused diagrams for cross-component mechanisms: e.g. sequence diagrams for authentication, state diagrams for connection management, DFDs for sensitive data, or block diagrams for observability.

Capture applicable security, access control, configuration, secrets, error handling, retries, timeouts, logging, metrics, tracing, auditing, health checks, reliability and resource management. State exact policies, limits and conventions; link NFRs and tests. Describe the mechanism here and operational usage in S15.

### S11 — Behavioral Models

**Visual lead:** Sequence diagrams for interactions; flowcharts for decisions; activity diagrams for workflows/concurrency; state diagrams for lifecycle behavior. Choose only the models that answer real questions.

Cover important happy paths, alternatives, failure/recovery paths and state transitions. Document triggers, guards, terminal states, side effects and failure policies that diagrams cannot express precisely. Reference requirements, component responsibilities and contracts rather than duplicate them.

### S12 — Foundation Setup & Development

**Visual lead:** Setup or delivery workflow, environment topology and component dependency diagram where useful.

Record repository layout, local development environment, pinned tools and dependencies, configuration strategy, coding standards, linting/formatting, testing foundation, CI, infrastructure setup, development tasks and implementation status. Use ordered prerequisites, commands, expected results and troubleshooting references. Link to repository scripts, pipelines and task trackers. Update this section as the environment evolves.

### S13 — Verification & Validation

**Visual lead:** Test workflow, scenario sequence diagrams or a flowchart of readiness gates where useful. Prefer tables for exact assertions and results.

Define test strategy, test levels, environments, test data, requirement coverage and acceptance/release criteria. Record functional, integration, end-to-end, performance, security and failure tests as applicable. Link executable tests and evidence; distinguish planned tests from observed outcomes.

| Test ID | Requirement / scenario | Expected result | Evidence / status |
|---|---|---|---|
| [T-ID] | [FR/NFR reference] | [Testable outcome] | [Link or status] |

### S14 — Deployment

**Visual lead:** Deployment diagram for target environments and a release/rollback flowchart when helpful.

Describe runtime topology, deployment prerequisites, artifact versions, environment promotion, provisioning, migration, release strategy, verification, rollback/recovery and handover. Use executable commands or authoritative pipeline/IaC links, with expected results and actions on failure. Do not duplicate topology if S07 already contains the authoritative view.

### S15 — Operations & Maintenance

**Visual lead:** Operational topology, telemetry flow, incident workflow or resource state diagram when relevant.

Capture service ownership, monitoring, SLIs/SLOs where applicable, dashboards, actionable alerts, incident handling, troubleshooting, support, backup/restore, patching, capacity and improvement work. Specify actual thresholds, escalation paths, recovery targets and runbook links. Keep current operational procedures accessible and validated. Link back to S05 and S10 instead of redefining design policies.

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

1. Start a project or change by filling the relevant scope and requirements sections.
2. Create the smallest set of diagrams that explains the affected system to the intended readers.
3. Add exact rules, contracts, decisions and acceptance criteria as supporting information.
4. During setup and development, link working artifacts and update the affected models.
5. Record verification evidence, deployment steps and operational details as they become relevant.
6. Review and maintain the same document instead of regenerating it for every phase.

Before considering a section adequate for its current purpose, check that the relevant diagram communicates the essential model, the supporting information is precise, unresolved questions are visible, and links and models agree with the latest confirmed requirements or implementation. A text-only section is acceptable when a diagram would add no clarity.

**Framework boundary:** Seven lifecycle phases, seventeen content sections, three primary dimensions, one shared document. The eleven diagram types are a selection catalog, not a mandatory deliverable list. Refine this framework only when real project use exposes a concrete gap.
