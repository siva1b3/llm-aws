# P02 — High-Level Design (HLD)

## 1. Discipline Objective

Apply P01 (Common Foundation) to analyze the problem from a system architecture perspective. Determine how the system should be organized into components, how they collaborate, and which system-level decisions best satisfy the requirements.

## 2. Scope and Boundaries

### In-Scope Considerations

Focus on system context, logical architecture, subsystem and service boundaries, responsibilities, communication, data ownership, system-level quality attributes, and architectural trade-offs.

### Out-of-Scope and Cross-Disciplinary Dependencies

Treat class and function design, detailed algorithms, physical infrastructure sizing, CI/CD, and operational runbooks as separate disciplines. Identify their architectural implications or required contracts when material, without designing them. Preserve previously agreed architecture unless a specific requirement justifies revisiting it.

## 3. Authoritative Engineering Sources

### Primary Architecture References

Consult the most relevant of the following:

- [Microsoft Azure Architecture Center](https://learn.microsoft.com/en-us/azure/architecture/) — architecture styles, integration patterns, and reference architectures.
- [AWS Architecture Center](https://aws.amazon.com/architecture/) and [Amazon Builders' Library](https://aws.amazon.com/builders-library/) — distributed architectures and system behavior.
- [Martin Fowler — Architecture](https://martinfowler.com/architecture/) — architectural boundaries, modularity, and evolution.
- [Carnegie Mellon Software Engineering Institute](https://www.sei.cmu.edu/) — software architecture and quality attributes.
- [Enterprise Integration Patterns](https://www.enterpriseintegrationpatterns.com/) — messaging and integration architecture.

### Supporting and Technology-Specific References

Use [Domain Language](https://www.domainlanguage.com/) for domain-driven design, [Microservices Patterns](https://microservices.io/patterns/index.html) for service architecture, and official technology documentation or applicable standards for specific architectural constraints. Follow P01's evidence rules; provider examples do not require adopting that provider.

## 4. System Requirements

### System Context, Functional and Non-Functional Requirements

Identify relevant users, external systems, use cases, workloads, trust boundaries, quality requirements, and constraints. Express measurable quality targets when provided or justified; do not invent targets or assume large-scale traffic.

## 5. Architectural Patterns and Styles

### Style Selection, Distributed Systems and Integration

Evaluate applicable styles such as modular monolith, layered architecture, microservices, or event-driven architecture. Select a style based on the actual domain, change patterns, scaling needs, and failure boundaries. Do not default to microservices or add a broker, cache, or gateway without a justified requirement.

## 6. System Decomposition

### Boundaries, Responsibilities and Dependencies

Identify components at a consistent abstraction level. Define each component's responsibility, data ownership, dependencies, and public interaction boundaries. Evaluate cohesion, coupling, and independent evolution. Distinguish logical components from physical deployment units.

## 7. System Interactions

### Communication, Interfaces, Data Flow and External Integration

Describe relevant end-to-end flows with producers, consumers, direction, and interaction type (synchronous or asynchronous). Specify system-level interface responsibilities and consistency or delivery expectations when material. Identify dependencies and trust boundaries without designing detailed payloads or internal implementation.

## 8. System Quality Attributes

Evaluate relevant scalability, availability, reliability, performance, security, maintainability, and extensibility requirements. Explain where attributes conflict and how the architectural choice balances them. Avoid claiming that a topology guarantees a quality attribute without evidence.

## 9. System-Level Failure Management

Identify material component or dependency failures, propagation paths, and degraded behavior. Establish system-level isolation and recovery expectations; leave implementation details and operational procedures to LLD and SRE.

## 10. Architectural Decisions

Compare viable architectural options and existing solutions using P01. Justify component boundaries, interaction models, and major technology choices where requested. Record decision, rationale, alternatives, consequences, and unresolved issues when an architecture decision record is useful.

## 11. Expected Design Outputs

Provide only relevant outputs: system context, logical component architecture, component responsibilities, interaction and data flows, failure scenarios, and architectural decisions. Apply P07 if supplied for visual presentation. Do not automatically generate every artifact for a narrow HLD question.
