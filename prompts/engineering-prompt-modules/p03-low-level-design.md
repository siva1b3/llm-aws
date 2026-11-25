# P03 — Low-Level Design (LLD)

## 1. Discipline Objective

Apply P01 (Common Foundation) to analyze the internal design of a software component, module, or service. Identify suitable implementation patterns, native capabilities, and design decisions that satisfy the component's requirements and contracts.

## 2. Scope and Boundaries

### In-Scope Considerations

Focus on internal responsibilities, modules, interfaces, data structures, state, dependency lifecycles, concurrency, failure handling, and code-level quality attributes.

### Out-of-Scope and Cross-Disciplinary Dependencies

Treat existing HLD decisions and external contracts as constraints unless the user requests changes or they make the requirement infeasible. Do not redesign the system topology, infrastructure, CI/CD pipeline, or SRE strategy. Identify relevant runtime and operational assumptions where they affect the implementation.

## 3. Authoritative Engineering Sources

### Primary Software Design References

Consult the most relevant of the following:

- [Gang of Four — Design Patterns](https://www.informit.com/store/design-patterns-elements-of-reusable-object-oriented-9780201633610) — object-oriented design patterns when appropriate to the language and problem.
- [Martin Fowler — Enterprise Application Architecture Patterns](https://martinfowler.com/eaaCatalog/) and [Refactoring](https://refactoring.com/) — application layering, data access, and maintainable software structure.
- [Microsoft Cloud Design Patterns](https://learn.microsoft.com/en-us/azure/architecture/patterns/) — applicable resilience, integration, and data-management patterns.
- [Amazon Builders' Library](https://aws.amazon.com/builders-library/) — timeouts, retries, idempotency, concurrency, and dependency failure behavior.

### Supporting and Technology-Specific Documentation

Consult [Enterprise Integration Patterns](https://www.enterpriseintegrationpatterns.com/), [Google Engineering Practices](https://google.github.io/eng-practices/), and [Google SRE](https://sre.google/books/) when relevant to the component. Give precedence to official language, runtime, framework, driver, and library documentation for actual implementation behavior and supported features. Follow P01's evidence rules.

## 4. Component Requirements

Identify the component's responsibility, inputs, outputs, side effects, invariants, constraints, and required behavior under normal and failure conditions. Respect established contracts and identify ambiguities that affect correctness.

## 5. Software Design Principles and Patterns

Evaluate applicable creational, structural, behavioral, enterprise application, and resilience patterns. Apply separation of concerns, appropriate coupling and cohesion, and dependency inversion where justified. Do not force object-oriented patterns into a problem better handled by a function or native language construct. Identify unnecessary abstractions and other material anti-patterns.

## 6. Internal Component Design

Define the smallest useful modules, functions, classes, and responsibilities. Choose abstractions based on actual state, lifecycle, behavior, and interface requirements. Keep implementation details encapsulated and specify dependency ownership. Avoid introducing layers, repositories, factories, or managers solely for architectural appearance.

## 7. Interfaces and Contracts

Specify relevant internal and external interfaces, input/output types, validation, side effects, error semantics, and compatibility expectations. Distinguish stable public contracts from internal implementation details.

## 8. Data Management

Identify appropriate data structures, internal flows, state ownership, persistence access, transaction boundaries, and consistency guarantees. Consider ordering, atomicity, duplicate processing, and concurrent updates when material. Verify whether the chosen data store supports the required semantics.

## 9. Dependency and Resource Management

Define ownership, initialization, reuse, availability, cleanup, and recovery of relevant resources. Evaluate native connection pools, drivers, lifecycle hooks, and resource limits before proposing custom mechanisms. Distinguish startup failure from runtime failure and logical lifecycle independence from process isolation.

## 10. Execution and Concurrency

Select synchronous, asynchronous, threaded, or process-based execution according to the runtime and workload. Consider blocking behavior, thread/process safety, shared state, bounded concurrency, cancellation, and shutdown where applicable. Do not assume that resources or singletons are shared across worker processes.

## 11. Error Handling and Resilience

Define behavior for relevant exceptions, timeouts, retries, partial failures, and dependency unavailability. Identify which layer owns retries and recovery. Consider retry safety, idempotency, bounded latency, failure isolation, and graceful degradation; do not duplicate driver or framework recovery mechanisms without a documented gap.

## 12. Application Security

Address relevant authentication, authorization, input validation, sensitive data handling, and trust-boundary enforcement at component interfaces. Do not expand into a full security architecture unless requested.

## 13. Native Technology Capabilities

Map the requirements to supported features of the current framework, runtime, driver, and maintained libraries. Identify any unmet requirement explicitly before proposing an extension or custom implementation. Verify version-specific behavior as required by P01.

## 14. Software Quality

Evaluate testability, maintainability, extensibility, performance, and necessary observability integration. Identify useful tests for normal behavior, failure paths, concurrency, and resource lifecycle when relevant. Distinguish design assumptions from measured or tested behavior.

## 15. Implementation-Level Decisions

Compare viable internal designs and justify the recommended responsibility boundaries, abstractions, dependencies, and execution model. Prefer minimal complexity consistent with correctness and the stated requirements.

## 16. Expected Design Outputs

Provide only applicable outputs: internal component structure, responsibility definitions, interface contracts, execution and state flows, failure behavior, pseudocode, or implementation guidance. Generate full implementation code only when requested or explicitly required by the task. Apply P07 if supplied. Do not expand a focused LLD problem into a complete application design.
